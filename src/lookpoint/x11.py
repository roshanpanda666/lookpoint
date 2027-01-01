"""Monitors, the mouse pointer and global shortcuts on X11."""
import os
import select
import threading
import time
from dataclasses import dataclass
from math import radians, tan

from Xlib import XK, X, display, error
from Xlib.ext import randr, xtest

VIEW_CM = 60  # assumed distance between eyes and screen


@dataclass(frozen=True)
class Monitor:
    name: str
    x: int
    y: int
    width: int
    height: int
    width_mm: int
    primary: bool

    @property
    def px_per_cm(self):
        return self.width / self.width_mm * 10 if self.width_mm else 96 / 2.54

    @property
    def deg(self):
        """Pixels per degree of visual angle."""
        return tan(radians(1)) * VIEW_CM * self.px_per_cm

    @property
    def builtin(self):
        return self.name.lower().startswith(("edp", "lvds", "dsi"))


def connect():
    if os.environ.get("XDG_SESSION_TYPE") == "wayland":
        raise RuntimeError("This is a Wayland session. Lookpoint can only move the mouse on X11: "
                           "log out and choose 'GNOME on Xorg' (or another X11 session).")
    try:
        d = display.Display()
    except (error.DisplayError, OSError) as e:
        raise RuntimeError(f"Cannot connect to the X server: {e}") from e
    if not d.query_extension("XTEST"):
        raise RuntimeError("The X server lacks the XTEST extension, which is needed to move the mouse.")
    return d


def monitors(d):
    root = d.screen().root
    return [Monitor(d.get_atom_name(m.name), m.x, m.y, m.width_in_pixels, m.height_in_pixels,
                    m.width_in_millimeters, bool(m.primary))
            for m in randr.get_monitors(root).monitors]


def choose_monitor(found, wish=None, beside_builtin_camera=True):
    """Without a wish: the laptop's own screen if its camera is used, else the primary one."""
    if wish:
        for m in found:
            if m.name.lower() == wish.lower():
                return m
        raise LookupError(f"No monitor is called '{wish}'. Found: " + ", ".join(m.name for m in found))
    if beside_builtin_camera:
        for m in found:
            if m.builtin:
                return m
    return next((m for m in found if m.primary), found[0])


class Pointer:
    """The mouse, in pixels of one monitor. Use it from one thread at a time."""

    def __init__(self, monitor):
        self._d, self._m = connect(), monitor
        self._root = self._d.screen().root

    def position(self):
        p = self._root.query_pointer()
        return p.root_x - self._m.x, p.root_y - self._m.y

    def move(self, x, y):
        xtest.fake_input(self._d, X.MotionNotify, x=x + self._m.x, y=y + self._m.y)
        self._d.sync()

    def click(self, x, y):
        self.move(x, y)
        time.sleep(0.02)  # lets the control below notice the pointer first
        xtest.fake_input(self._d, X.ButtonPress, 1)
        self._d.sync()
        try:
            time.sleep(0.04)
        finally:
            xtest.fake_input(self._d, X.ButtonRelease, 1)
            self._d.sync()

    def scroll(self, clicks, down):
        """Turns the wheel where the pointer is; the window below it decides what that means."""
        button = 5 if down else 4
        for _ in range(max(1, int(clicks))):
            xtest.fake_input(self._d, X.ButtonPress, button)
            xtest.fake_input(self._d, X.ButtonRelease, button)
        self._d.sync()

    def close(self):
        self._d.close()


MODIFIERS = {"ctrl": X.ControlMask, "alt": X.Mod1Mask, "shift": X.ShiftMask, "super": X.Mod4Mask}
_LOCKS = (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask)  # Caps Lock and Num Lock must not matter


def parse_shortcut(text):
    """'ctrl+alt+p' to a modifier mask and a key symbol."""
    *mods, key = text.lower().replace(" ", "").split("+")
    sym = XK.string_to_keysym(key) or XK.string_to_keysym(key.capitalize())
    if not sym or not mods or any(m not in MODIFIERS for m in mods):
        raise ValueError(f"'{text}' is not a shortcut. Example: ctrl+alt+p")
    mask = 0
    for m in mods:
        mask |= MODIFIERS[m]
    return mask, sym


class Hotkeys:
    """Shortcuts that work in every program. Calls the functions on its own thread."""
    REPEAT = 0.6  # a key held down repeats; those presses do not count

    def __init__(self, actions):
        """actions: {'ctrl+alt+p': function}"""
        self._d = connect()
        self._keys, self._last = {}, {}
        root = self._d.screen().root
        for text, action in actions.items():
            mask, sym = parse_shortcut(text)
            code = self._d.keysym_to_keycode(sym)
            refused = error.CatchError(error.BadAccess)
            for lock in _LOCKS:
                root.grab_key(code, mask | lock, True, X.GrabModeAsync, X.GrabModeAsync, onerror=refused)
            self._d.sync()
            if refused.get_error():
                self._d.close()
                raise RuntimeError(f"Another program already uses {text}. Choose another with --pause-key or --quit-key.")
            self._keys[code, mask] = action
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        relevant = X.ControlMask | X.Mod1Mask | X.ShiftMask | X.Mod4Mask
        while self._running:
            if not self._d.pending_events():
                select.select([self._d.fileno()], [], [], 0.2)
                continue
            e = self._d.next_event()
            if e.type != X.KeyPress:
                continue
            key = e.detail, e.state & relevant
            now, before = time.monotonic(), self._last.get(key, float("-inf"))
            self._last[key] = now
            if key in self._keys and now - before > self.REPEAT:
                self._keys[key]()

    def close(self):
        self._running = False
        if self._thread is not threading.current_thread():
            self._thread.join(1)
        self._d.close()
