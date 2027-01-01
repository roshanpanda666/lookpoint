"""The `lookpoint` command."""
import argparse
import fcntl
import os
import signal
import sys
import threading
import time
from pathlib import Path


def _between(kind, limits):
    """For argparse: a number within these limits."""
    def number(text):
        value = kind(text)
        if not limits[0] <= value <= limits[1]:
            raise argparse.ArgumentTypeError(f"{text} is not between {limits[0]} and {limits[1]}")
        return value
    number.__name__ = kind.__name__  # argparse names it when the text is no number
    return number


def main(argv=None):
    from . import store

    p = argparse.ArgumentParser(prog="lookpoint", description="Move the mouse with your eyes, click with a pinch.")
    p.add_argument("command", nargs="?", default="run", choices=["run", "calibrate", "check", "preview", "gui"],
                   help="run (default): calibrates first if needed; calibrate: measure your eyes again; "
                        "check: test the setup; preview: show what the camera sees, without touching the mouse; "
                        "gui: the control window, which has its own settings and ignores the options below")
    p.add_argument("--camera", help="for calibrate, check and preview: device, number or part of its name "
                                    "(default: the built-in one)")
    p.add_argument("--monitor", help="for calibrate: name of the monitor to control (default: the laptop's own)")
    p.add_argument("--no-snap", action="store_true", help="do not jump to buttons and links")
    p.add_argument("--no-scroll", action="store_true", help="do not scroll when the index finger flicks")
    p.add_argument("--scroll-speed", type=_between(int, store.SCROLL_SPEED), default=3, metavar="N",
                   help="wheel steps per flick of the index finger, 1 to 10 (default: %(default)s)")
    p.add_argument("--sensitivity", type=_between(float, store.SENSITIVITY), default=1.0, metavar="F",
                   help="how far the cursor travels when the pinched hand moves, 0.3 to 3 (default: %(default)s)")
    p.add_argument("--pause-key", default="ctrl+alt+p", metavar="KEYS", help="default: %(default)s")
    p.add_argument("--quit-key", default="ctrl+alt+q", metavar="KEYS", help="default: %(default)s")
    a = p.parse_args(argv)
    try:
        sys.exit({"run": run, "calibrate": run, "check": check, "preview": preview, "gui": gui}[a.command](a))
    except (RuntimeError, LookupError, ValueError) as e:
        sys.exit(f"lookpoint: {e}")
    except KeyboardInterrupt:
        sys.exit(130)


def _only_one():
    """Two of them would fight over the mouse. The lock ends with the process."""
    f = open(Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / f"lookpoint-{os.getuid()}.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Lookpoint is already running.") from None
    return f


def run(a):
    import tkinter as tk

    from . import store
    from .tracking import cameras, choose_camera
    from .x11 import choose_monitor, connect, monitors, parse_shortcut

    parse_shortcut(a.pause_key), parse_shortcut(a.quit_key)
    lock = _only_one()
    d = connect()
    found = monitors(d)
    d.close()
    saved = None if a.command == "calibrate" else store.load()
    root = tk.Tk()
    root.withdraw()
    app = App(root, a)
    if saved:
        camera = next((c for c in cameras() if c.name == saved.camera), None)
        monitor = next((m for m in found if (m.name, m.width, m.height) == (saved.monitor, saved.width, saved.height)), None)
        if camera is None:
            raise RuntimeError(f"The camera of the calibration is not connected: {saved.camera}. "
                               "Connect it, or run: lookpoint calibrate")
        if monitor is None:
            raise RuntimeError(f"The calibrated monitor {saved.monitor} ({saved.width}x{saved.height}) is not there. "
                               "Connect it, or run: lookpoint calibrate")
        app.control(camera, monitor, saved)
    else:
        camera = choose_camera(a.camera)
        app.calibrate(camera, choose_monitor(found, a.monitor, camera.builtin))
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: app.quit())
    try:
        root.mainloop()
    finally:
        app.close()
        lock.close()
    if app.error:
        raise RuntimeError(app.error)


class App:
    """Ties the parts together. Everything here runs on the main thread, except `toggle` and `quit`,
    which only leave a note for it."""
    POOR_DEG = 5.0  # a calibration worse than this does not replace a better one

    def __init__(self, root, args):
        self.root, self.args, self.error = root, args, None
        self.quit_on_failure = True  # the control window rather shows what went wrong and stays open
        self._engine = self._controller = self._label = self._keys = self._targets = self._pointer = None
        self._window = self._make = None
        self.calibrating = False
        self._toggle, self._quit = threading.Event(), threading.Event()
        self._poll()

    def toggle(self):
        self._toggle.set()

    def quit(self):
        self._quit.set()

    @property
    def engine(self):
        """The camera and the models, while they run."""
        return self._engine

    @property
    def controller(self):
        """What the eyes and the hand do to the mouse, while something is controlled."""
        return self._controller

    @property
    def status(self):
        """The word for ui.StatusLabel, or None while nothing is controlled."""
        if not self._controller:
            return None
        e = self._engine
        return ("off" if not e else "starting" if e.brightness is None else
                "dark" if e.dark else self._controller.state)

    # --- calibration ---

    def calibrate(self, camera, monitor, then=None):
        """then(window): called instead of taking control when the calibration window closes."""
        from . import store
        from .ui import CalibrationWindow

        def saved_for(o):
            return store.Saved(o.model, camera.name, monitor.name, monitor.width, monitor.height,
                               o.error / monitor.deg, o.error / monitor.px_per_cm)

        def keep_old(new):
            old = store.load()
            same = old and (old.camera, old.monitor, old.width, old.height) == \
                (new.camera, new.monitor, new.width, new.height)
            return old if same and new.error_deg > self.POOR_DEG and old.error_deg < new.error_deg else None

        def describe(o):
            new = saved_for(o)
            text = (f"Average gaze error: {new.error_cm:.1f} cm ({new.error_deg:.1f}°), "
                    f"worst dot {o.worst / monitor.px_per_cm:.1f} cm.")
            print(text)
            if old := keep_old(new):
                return (f"{text}\n\nThat is worse than your last calibration ({old.error_cm:.1f} cm), so I kept that one.\n"
                        "Try again in even light, with your whole face in view.")
            store.save(new)
            if o.still_steps:
                text += (f"\n\nYour head hardly moved in {o.still_steps} of the moving steps, "
                         "so the cursor may drift when you shift in your seat.")
            return text

        def done(window):
            self._window, self.calibrating = None, False
            if window.error:
                self.error = window.error
            if then:
                return then(window)
            if self.error or not window.run.outcome or self.args.command == "calibrate":
                return self.root.quit()
            self.control(camera, monitor, store.load())
        self.calibrating = True  # before the window: opening it lets other windows run, and the camera is needed here
        try:
            self._window = CalibrationWindow(self.root, monitor, camera, describe, done)
        except BaseException:
            self.calibrating = False
            raise

    # --- control ---

    def control(self, camera, monitor, saved=None):
        """saved: the calibration, or None for hand only, where the eyes do not move the cursor."""
        from . import targets
        from .control import Controller
        from .ui import StatusLabel
        from .x11 import Hotkeys, Pointer

        self._toggle.clear()
        self._camera, self._monitor = camera, monitor
        self._snap = not self.args.no_snap and targets.available()
        if not self.args.no_snap and not self._snap:
            print("Snapping is off: install python3-gi and gir1.2-atspi-2.0 for it.")
        self._pointer = Pointer(monitor)
        self._keys = Hotkeys({self.args.pause_key: self.toggle, self.args.quit_key: self.quit})
        self._make = lambda: Controller(
            saved and saved.model, monitor.width, monitor.height, monitor.px_per_cm, monitor.deg, self._pointer,
            self._targets or (lambda: []), saved and saved.error_deg,
            scroll=not self.args.no_scroll, scroll_clicks=self.args.scroll_speed,
            sensitivity=self.args.sensitivity)
        self._label = StatusLabel(self.root, monitor, self.toggle)
        print(f"Control is on for {monitor.name}{'' if saved else ', hand only'}. "
              f"{self.args.pause_key} pauses, {self.args.quit_key} quits.")
        self._resume()

    def _resume(self):
        from .targets import TargetFinder
        from .tracking import Engine

        if self._snap:
            self._targets = TargetFinder(self._monitor)
        c = self._controller = self._make()
        on_face = (lambda t, r: c.on_face(t, r and r.features, r is None or r.steady)) if c.gaze else None
        self._engine = Engine(self._camera.path, on_face, c.on_hand, self._failed)

    def _pause(self):
        """Closes the camera, too."""
        self._engine.stop()
        self._engine = None
        if self._targets:
            self._targets.close()
            self._targets = None

    def _failed(self, text):
        self.error = text
        if self.quit_on_failure:
            self.quit()

    def _poll(self):
        if self._quit.is_set():
            return self.root.quit()
        if self._controller:
            if self._toggle.is_set():
                self._toggle.clear()
                self._pause() if self._engine else self._resume()
            self._label.show(self.status)
        self.root.after(80, self._poll)

    def stop_control(self):
        """Gives the mouse and the shortcuts back. The windows stay."""
        if self._engine:
            self._pause()
        if self._label:
            self._label.close()
            self._label = None
        if self._keys:
            self._keys.close()
            self._keys = None
        if self._pointer:
            self._pointer.close()
            self._pointer = None
        self._controller = self._make = None

    def close(self):
        if self._window:
            self._window.stop()
        self.stop_control()


def gui(a):
    """The control window: start, stop, calibrate and the settings, all in one place."""
    from .gui import open_window

    return open_window(a)


def check(a):
    from . import store, targets
    from .tracking import DARK, Engine, cameras, choose_camera
    from .x11 import Hotkeys, choose_monitor, connect, monitors

    bad = False

    def report(ok, text):
        nonlocal bad
        bad |= not ok
        print(("ok    " if ok else "FAIL  ") + text)

    camera = monitor = None
    try:
        d = connect()
        found = monitors(d)
        d.close()
        report(True, "X11 with XTEST; monitors: " + ", ".join(f"{m.name} {m.width}x{m.height}" for m in found))
        Hotkeys({a.pause_key: lambda: None, a.quit_key: lambda: None}).close()
        report(True, f"shortcuts {a.pause_key} and {a.quit_key} are free")
        print("      cameras: " + (", ".join(f"{c.path} {c.name}" for c in cameras()) or "none"))
        camera = choose_camera(a.camera)
        monitor = choose_monitor(found, a.monitor, camera.builtin)
        print(f"      a new calibration would use {camera.path} and {monitor.name}")
    except (RuntimeError, LookupError, ValueError) as e:
        report(False, str(e))
    snap = targets.available()
    print("ok    accessibility bindings for snapping" if snap else
          "note  snapping is off: install python3-gi and gir1.2-atspi-2.0")
    if camera:
        seen, errors = {"face": 0, "hand": 0, "frames": 0}, []

        def face(t, r):
            seen["frames"] += 1
            seen["face"] += r is not None
        e = Engine(camera.path, face, lambda t, h: seen.update(hand=seen["hand"] + (h is not None)), errors.append)
        time.sleep(6)
        fps, light = e.fps, e.brightness
        e.stop()
        if errors or light is None:
            report(False, "camera: " + (errors[0] if errors else "no pictures"))
        else:
            report(light >= DARK, f"camera: {fps:.0f} pictures a second, brightness {light:.0f} of 255"
                   + ("" if light >= DARK else ". The picture is black: open the shutter or turn on a light"))
            print(f"      in {seen['frames']} pictures: a face in {seen['face']}, a hand in {seen['hand']}")
    s = store.load()
    print(f"      calibration: {s.camera} on {s.monitor}, error {s.error_cm:.1f} cm" if s else "      not calibrated yet")
    return int(bad)


def preview(a):
    """What the models see, to find good light and to practise the pinch and the flick."""
    import cv2

    from .core.hand import FistPause, PinchAim, ScrollFlick
    from .tracking import FaceTracker, HandTracker, choose_camera, open_capture

    capture = open_capture(choose_camera(a.camera).path)
    face, hand, pinch, fist = FaceTracker(), HandTracker(), PinchAim(1000), FistPause()
    scroll, flicked = ScrollFlick(enabled=not a.no_scroll), ("", float("-inf"))
    title = "Lookpoint preview (Esc closes)"
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError("The camera delivers no pictures.")
            t = time.monotonic() * 1000
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            f, h = face.detect(rgb, t), hand.detect(rgb, t)
            pinch.process(h, t)
            fist.process(h, t)
            if flick := scroll.process(h, t, fist.paused or pinch.down):
                flicked = ("down" if flick.down else "up", t)
            height, width = bgr.shape[:2]
            if f:
                for i in (33, 133, 159, 145, 263, 362, 386, 374):
                    cv2.circle(bgr, f.landmarks[i].astype(int).tolist(), 2, (120, 220, 120), -1)
                for i in (468, 473):  # iris centres
                    cv2.circle(bgr, f.landmarks[i].astype(int).tolist(), 4, (255, 232, 61), 2)
            if h:
                for x, y, _ in hand.landmarks:
                    cv2.circle(bgr, (int(x * width), int(y * height)), 4, (61, 165, 255), -1)
            bgr = cv2.flip(bgr, 1)
            lines = [f"eyes: {'steady' if f.steady else 'blink'}" if f else "eyes: no face",
                     f"hand: {h.pose.value}, pinch {h.pinch:.2f}{' PINCHED' if pinch.down else ''}" if h else "hand: none",
                     f"flick: SCROLLED {flicked[0].upper()}" if t - flicked[1] < 1200 else
                     "flick: bend the index finger to scroll",
                     "paused by fist (open palm resumes)" if fist.paused else ""]
            for i, line in enumerate(lines):
                cv2.putText(bgr, line, (20, 40 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imshow(title, bgr)
            if cv2.waitKey(1) == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return 0
    finally:
        capture.release()
        cv2.destroyAllWindows()
