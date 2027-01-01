"""Runs the real program with a simulated camera: windows, mouse, shortcuts and files are the real ones.

Started by test_desktop.py on a virtual screen.
"""
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from Xlib import XK, X, display
from Xlib.ext import xtest

from lookpoint import cli, store, targets, tracking, ui
from lookpoint.core.calibration import Phase
from sim import FRAME, Person, hand

SPEED = 8  # the simulated camera's clock runs this much faster during the calibration
app = calibration = None
look, fingers = (960, 540), None
engines = []


class FakeEngine:
    """Stands in for camera and models."""
    fps, brightness, dark = 30.0, 100.0, False

    def __init__(self, path, on_face, on_hand=None, on_error=print):
        self.on_face, self.on_hand, self.running = on_face, on_hand, True
        engines.append(self)
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        person, t = Person(), time.monotonic() * 1000
        rest = dict(person.head)
        while self.running:
            if self.on_hand is None:
                f = person.calibrate(calibration and calibration.run, t, rest, look)
                time.sleep(FRAME / 1000 / SPEED)
            else:
                f = person.features(*look)
                time.sleep(FRAME / 1000)
            t += FRAME
            self.on_face(t, tracking.FaceReading(f, 0.0, None, True))
            if self.on_hand:
                self.on_hand(t, fingers)

    def stop(self):
        self.running = False
        if self.thread is not threading.current_thread():
            self.thread.join()


class Window(ui.CalibrationWindow):
    def __init__(self, *a):
        global calibration
        super().__init__(*a)
        calibration = self


tracking.Engine = ui.Engine = FakeEngine
ui.CalibrationWindow = Window
cam = tracking.Camera("/dev/none", "Simulated camera", True)
tracking.cameras, tracking.choose_camera = lambda: [cam], lambda wish=None: cam
targets.available = lambda: False  # snapping needs a desktop session

BUTTONS = """
import tkinter as tk, sys
r = tk.Tk(); r.geometry('1920x1000+0+0')
for name, x, y in (('A', 400, 300), ('B', 1500, 700)):
    tk.Button(r, text=name, command=lambda n=name: print(n, flush=True)).place(x=x, y=y, width=240, height=160, anchor='center')
for button, way in ((4, 'up'), (5, 'down')):
    r.bind_all(f'<Button-{button}>', lambda e, w=way: print('scroll ' + w, flush=True))
r.update(); print('ready', flush=True)
r.mainloop()
"""


def wait(what, test, seconds=10):
    end = time.monotonic() + seconds
    while not test():
        if time.monotonic() > end:
            raise AssertionError(f"timed out: {what}")
        time.sleep(0.03)
    print("ok", what, flush=True)


def script():
    global look, fingers
    d = display.Display()

    def key(*names):
        codes = [d.keysym_to_keycode(XK.string_to_keysym(n)) for n in names]
        for c in codes:
            xtest.fake_input(d, X.KeyPress, c)
        for c in reversed(codes):
            xtest.fake_input(d, X.KeyRelease, c)
        d.sync()

    def cursor():
        p = d.screen().root.query_pointer()
        return p.root_x, p.root_y

    near = lambda x, y, r=110: np.hypot(cursor()[0] - x, cursor()[1] - y) < r
    wait("calibration window", lambda: calibration)
    time.sleep(0.5)
    key("space")
    wait("calibration started", lambda: calibration.run.phase is Phase.FIT)
    wait("calibration done", lambda: calibration.run.phase is Phase.DONE, 60)
    outcome = calibration.run.outcome
    print(f"   error {outcome.error / 58:.2f} degrees", flush=True)
    wait("calibration saved", store.load)
    time.sleep(0.3)
    key("space")
    wait("control started", lambda: engines[-1].on_hand)
    buttons = subprocess.Popen([sys.executable, "-c", BUTTONS], stdout=subprocess.PIPE, text=True)
    pressed, scrolled = [], []
    assert buttons.stdout.readline().strip() == 'ready'  # a busy computer takes its time to show them

    def listen():
        for line in buttons.stdout:
            (scrolled if line.startswith("scroll") else pressed).append(line.strip())
    threading.Thread(target=listen, daemon=True).start()
    try:
        time.sleep(1.5)
        fingers, look = hand(0.8), (400, 300)
        wait("cursor follows to A", lambda: near(400, 300))
        look = (1500, 700)
        wait("cursor follows to B", lambda: near(1500, 700))
        time.sleep(0.5)
        fingers = hand(0.15)
        time.sleep(0.1)
        look = (400, 300)  # look away while still pinching
        time.sleep(0.4)
        assert near(1500, 700), "the cursor must wait for the fingers"
        fingers = hand(0.8)
        wait("pinch pressed B", lambda: pressed == ["B"])
        wait("cursor follows again", lambda: near(400, 300))

        def stroke(*places):
            """Bends the index finger, about one camera frame per place."""
            global fingers
            for tip in places:
                fingers = hand(0.8, tip_y=tip)
                time.sleep(0.04)
        time.sleep(0.4)  # right after a click the finger has to rest first
        stroke(0.0, 0.15, 0.30, 0.45, 0.60)
        wait("an index flick scrolled down", lambda: scrolled)
        time.sleep(0.5)
        stroke(0.45, 0.30, 0.15, 0.0)  # the way back must not scroll up
        time.sleep(0.5)
        assert scrolled == ["scroll down"] * 3, scrolled
        stroke(-0.15, -0.30, -0.45, -0.60)
        wait("a flick the other way scrolled up", lambda: scrolled[3:] == ["scroll up"] * 3)
        stroke(-0.45, -0.30, -0.15, 0.0)
        time.sleep(0.5)
        assert len(scrolled) == 6 and pressed == ["B"], (scrolled, pressed)

        key("Control_L", "Alt_L", "p")
        wait("shortcut closes the camera", lambda: not engines[-1].running)
        time.sleep(0.2)  # a frame already on its way may still count
        look, before = (1500, 700), cursor()
        time.sleep(0.7)
        assert cursor() == before, "the cursor must rest while paused"
        key("Control_L", "Alt_L", "p")
        wait("shortcut resumes", lambda: engines[-1].running and near(1500, 700))

        xtest.fake_input(d, X.MotionNotify, x=900, y=900)
        d.sync()
        time.sleep(0.5)
        assert cursor() == (900, 900), "the real mouse must win"
        wait("eyes take over after the mouse rests", lambda: near(1500, 700))
        assert pressed == ["B"]
    finally:
        buttons.terminate()
    key("Control_L", "Alt_L", "q")


failure = []


def guarded():
    try:
        script()
    except BaseException as e:
        failure.append(e)
        import os
        print("FAILED", repr(e), flush=True)
        os._exit(1)


t = threading.Thread(target=guarded, daemon=True)
t.start()
try:
    cli.main([])
except SystemExit as e:
    assert not e.code, e.code
t.join(5)
print("SESSION OK", flush=True)
