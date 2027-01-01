"""The two windows: the calibration screen and the small status label. Tk, main thread only."""
import queue
import time
import tkinter as tk

from .core.calibration import Calibration, Phase
from .tracking import Engine

BACK, INK, ACCENT = "#070b10", "#ffffff", "#3de8ff"

INTRO = """Sit the way you normally do, with light on your face.

Look at the white centre of each dot until it moves. The dots jump around,
and each one waits until your eyes are still.
Near the end you keep looking at a dot while you move your head.

It takes one and a half to two minutes.

Press Space or click to begin. Esc closes this."""


def _bare_window(root, geometry):
    """A window without a frame, above all others, on an exact place."""
    w = tk.Toplevel(root, bg=BACK)
    w.overrideredirect(True)
    w.geometry(geometry)
    w.attributes("-topmost", True)
    return w


class CalibrationWindow:
    """Covers one monitor. `done(calibration)` is called when it closes; the result is in its `outcome`."""

    def __init__(self, root, monitor, camera, describe, done):
        """describe(outcome): text to show at the end."""
        self._m, self._describe, self._done = monitor, describe, done
        self.run = Calibration(monitor.width, monitor.height, monitor.deg)
        self.error = None
        self._readings = queue.SimpleQueue()
        self._seen, self._message = time.monotonic(), INTRO
        self._dot, self._since, self._shown = None, 0.0, 0.0
        self._w = _bare_window(root, f"{monitor.width}x{monitor.height}+{monitor.x}+{monitor.y}")
        self._c = tk.Canvas(self._w, bg=BACK, highlightthickness=0, cursor="none")
        self._c.pack(fill="both", expand=True)
        for event in ("<space>", "<Return>", "<Button-1>"):
            self._w.bind(event, self._go)
        self._w.bind("<Escape>", lambda e: self._close())
        self._w.update()
        self._w.focus_force()
        self._engine = Engine(camera.path, lambda t, r: self._readings.put((t, r)), on_error=self._failed)
        self._tick()

    def _failed(self, text):
        self.error = text

    def _go(self, _):
        if self.run.phase is Phase.READY and not self.error:
            self._message = None
            self.run.start()
        elif self.run.phase is Phase.DONE or self.error:
            self._close()

    def stop(self):
        self._engine.stop()

    def _close(self):
        self.stop()
        self._w.destroy()
        self._done(self)

    def _tick(self):
        before = self.run.phase
        while not self._readings.empty():
            t, reading = self._readings.get()
            if reading is None:
                continue
            self._seen = time.monotonic()
            if reading.steady:
                self.run.feed(reading.features, t)
        if before is not Phase.DONE and self.run.phase is Phase.DONE:
            self._message = self._describe(self.run.outcome) + "\n\nPress Space or click to close."
        self._draw()
        if self._w.winfo_exists():
            self._w.after(16, self._tick)

    def _text(self):
        if self.error:
            return f"{self.error}\n\nPress Space or click to close."
        if self.run.phase is not Phase.DONE:
            if self._engine.dark:
                return "The camera picture is black. Open its shutter or turn on a light."
            if time.monotonic() - self._seen > 1.5 and self.run.phase is not Phase.READY:
                return "I cannot see your face."
        return self._message or self.run.hint

    def _draw(self):
        c, u = self._c, self._m.deg / 58  # drawn for a screen with 58 pixels per degree
        c.delete("all")
        if text := self._text():
            c.create_text(self._m.width / 2, self._m.height / 2, text=text, fill=INK, justify="center",
                          font=("Sans", -round(24 * u)), width=self._m.width * 0.7)
        if (dot := self.run.dot) is None or self.error:
            return
        if dot != self._dot:
            self._dot, self._since, self._shown = dot, time.monotonic(), 0.0
        # A ring closes in on each new dot to catch the eye, then fills up while the eyes hold still.
        far = (1 - min(1, (time.monotonic() - self._since) / 0.35)) ** 3
        self._shown += (self.run.progress - self._shown) * 0.18
        x, y = dot
        ring = lambda r: (x - r, y - r, x + r, y + r)
        r = (24 + 46 * far) * u
        c.create_oval(ring(r), outline="#1c5a66", width=3 * u)
        if self._shown > 0.01:
            c.create_arc(ring(r), start=90, extent=-359.9 * min(1, self._shown), style="arc", outline=ACCENT, width=5 * u)
        c.create_oval(ring(9 * u), fill=ACCENT, outline="")
        c.create_oval(ring(3.5 * u), fill=INK, outline="")


class StatusLabel:
    """A small label in the bottom right corner. It shows what Lookpoint does; a click pauses or resumes."""
    LOOKS = {"on": ("Following your eyes", "#35d07f"), "no face": ("No face", "#8a94a0"),
             "away": ("Looking away", "#8a94a0"), "mouse": ("Mouse in use", "#8a94a0"),
             "pinch": ("Pinch", ACCENT), "paused": ("Paused", "#ffa53d"), "off": ("Paused, camera off", "#ffa53d"),
             "dark": ("Camera picture is black", "#ff6b6b"), "starting": ("Starting", "#8a94a0"),
             "hand": ("Following your hand", "#35d07f"), "no hand": ("No hand", "#8a94a0"),
             "elsewhere": ("Mouse is on another monitor", "#8a94a0")}
    WIDTH, HEIGHT = 220, 26

    def __init__(self, root, monitor, clicked):
        m = monitor
        self._w = _bare_window(root, f"{self.WIDTH}x{self.HEIGHT}+{m.x + m.width - self.WIDTH - 8}"
                                     f"+{m.y + m.height - self.HEIGHT - 8}")
        self._label = tk.Label(self._w, bg=BACK, font=("Sans", 10))
        self._label.pack(fill="both", expand=True)
        self._label.bind("<Button-1>", lambda e: clicked())
        self._state = None

    def show(self, state):
        if state != self._state:
            self._state = state
            text, color = self.LOOKS[state]
            self._label.config(text=f"● {text}", fg=color)

    def close(self):
        self._w.destroy()
