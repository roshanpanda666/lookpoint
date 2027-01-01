"""Runs the real control window with a simulated camera: widgets, mouse, shortcuts and files are real.

Started by test_desktop.py on a virtual screen. First hand only, then a calibration and the eyes.
"""
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from lookpoint import cli, gui, store, targets, tracking, ui
from lookpoint.core.calibration import Phase
from sim import FRAME, Person, hand

window = None
fingers = hand(0.8)
engines = []


class FakeCamera:
    """Stands in for camera and models. Without callbacks it only delivers the picture, as the preview
    of the window does."""
    fps, brightness, dark = 30.0, 100.0, False

    def __init__(self, path, on_face, on_hand=None, on_error=print):
        self.on_face, self.on_hand, self.running = on_face, on_hand, True
        self.keep_frame, self.frame = False, None
        engines.append(self)
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        person, t = Person(), time.monotonic() * 1000
        rest, speed = dict(person.head), 8 if self.on_face and not self.on_hand else 1  # hurry the calibration
        picture = np.zeros((120, 160, 3), np.uint8)
        picture[:, :, 1] = 150  # a green square is a picture too
        while self.running:
            time.sleep(FRAME / 1000 / speed)
            t += FRAME
            self.frame = picture if self.keep_frame else None
            if self.on_face:
                screen = window.app._window
                f = person.calibrate(screen and screen.run, t, rest, (1400, 700))
                self.on_face(t, tracking.FaceReading(f, 0.0, None, True))
            if self.on_hand:
                self.on_hand(t, fingers)

    def stop(self):
        self.running = False
        if self.thread is not threading.current_thread():
            self.thread.join()
        self.frame = None


JOBS = queue.Queue()


class Recorded(gui.ControlWindow):
    """The window, plus a hatch through which the test hands it work. Tk belongs to one thread."""

    def __init__(self, *a):
        global window
        super().__init__(*a)
        window = self
        self.root.after(20, self._pump)

    def _pump(self):
        while True:
            try:
                work, answer = JOBS.get_nowait()
            except queue.Empty:
                break
            try:
                answer.put(("value", work()))
            except BaseException as e:  # noqa: BLE001 - handed to the thread that asked
                answer.put(("error", e))
        self.root.after(20, self._pump)


class SlowWindow(ui.CalibrationWindow):
    """Opens slowly, so that the control window surely refreshes meanwhile."""
    def __init__(self, root, *a):
        end = time.monotonic() + 0.3
        while time.monotonic() < end:
            root.update()
        super().__init__(root, *a)


ui.CalibrationWindow = SlowWindow
tracking.Engine = ui.Engine = FakeCamera
gui.ControlWindow = Recorded
cam = tracking.Camera("/dev/none", "Simulated camera", True)
tracking.cameras, tracking.choose_camera = lambda: [cam], lambda wish=None: cam
targets.available = lambda: False  # snapping needs a desktop session


def wait(what, test, seconds=10):
    end = time.monotonic() + seconds
    while not test():
        if time.monotonic() > end:
            raise AssertionError(f"timed out: {what}")
        time.sleep(0.03)
    print("ok", what, flush=True)


def call(work):
    """Runs `work` on the thread of the window, where Tk wants to be, and waits for it."""
    answer = queue.Queue()
    JOBS.put((work, answer))
    kind, value = answer.get(timeout=20)
    if kind == "error":
        raise value
    return value


def script():
    global fingers
    wait("the window is there", lambda: window)
    wait("cameras are found", lambda: window.cameras)
    call(lambda: window.set_mode("hand"))
    wait("the mode is kept in a file", lambda: store.load_settings().mode == "hand")

    call(window.start)
    wait("control runs without any calibration", lambda: window.app.status == "hand")
    assert window.app.controller.gaze is False
    fingers = hand(0.8, x=0.3)
    time.sleep(0.5)
    before = window.app._pointer.position()
    fingers = hand(0.8, x=0.4)
    wait("the hand carries the cursor", lambda: window.app._pointer.position()[0] > before[0] + 100)
    fingers = None
    wait("the window notices the hand is gone", lambda: window.app.status == "no hand")
    fingers = hand(0.8)

    call(window.pause)
    wait("the camera is off while paused", lambda: window.app.status == "off" and not engines[-1].running)
    call(window.pause)
    wait("and on again afterwards", lambda: window.app.status == "hand")

    call(lambda: window.set_preview(True))
    wait("the camera picture reaches the window", lambda: window.photo is not None)

    call(lambda: window.set_scroll_speed(7))
    call(lambda: window.set_scroll(False))
    assert window.app.controller.scroll.clicks == 7, "the speed did not reach the running controller"
    assert window.app.controller.scroll.enabled is False, "the switch did not reach it"
    call(lambda: window.set_shortcut("pause_key", "ctrl+alt+q"))
    call(lambda: window.set_shortcut("quit_key", "nonsense"))
    assert (window.settings.pause_key, window.settings.quit_key) == ("ctrl+alt+p", "ctrl+alt+q")
    call(lambda: window.set_snap(False))  # this one starts the control again
    wait("control runs again after a setting that needs it", lambda: window.app.status == "hand")
    wait("the settings are in the file", lambda: _saved() == (7, False, False, "hand"))
    assert window.app.controller.scroll.clicks == 7, "the new controller lost the speed"

    call(window.stop)
    assert window.app.status is None and window.app.controller is None
    call(lambda: setattr(window, "photo", None))
    wait("the preview opens the camera by itself once control is off",
         lambda: window.preview_engine is not None)
    wait("and shows a new picture", lambda: window.photo is not None)

    call(lambda: window.set_mode("eyes"))
    call(window.start)
    assert window.app.status is None and "no calibration" in call(lambda: window._message.cget("text"))
    call(window.calibrate)
    assert window.app.calibrating and window.preview_engine is None, "only one may have the camera"
    call(lambda: window.app._window._close())
    wait("a calibration can be stopped", lambda: not window.app.calibrating)
    assert store.load() is None
    call(window.calibrate)
    call(lambda: window.app._window._go(None))
    wait("the calibration is done", lambda: window.app._window.run.phase is Phase.DONE, 60)
    call(lambda: window.app._window._go(None))
    wait("its error is in the window",
         lambda: f"{store.load().error_cm:.1f} cm" in call(lambda: window._calibration.cget("text")))
    call(window.start)
    wait("the eyes move the cursor", lambda: window.app.status == "on"
         and np.hypot(*np.subtract(window.app._pointer.position(), (1400, 700))) < 110)
    window.app._failed("The camera stopped delivering pictures.")
    wait("a camera that fails stops the control and not the window", lambda: window.app.status is None)
    assert "stopped delivering" in call(lambda: window._message.cget("text"))
    call(window.quit)


def _saved():
    s = store.load_settings()
    return s.scroll_speed, s.scroll, s.snap, s.mode


def guarded():
    try:
        script()
    except BaseException as e:
        import os
        print("FAILED", repr(e), flush=True)
        os._exit(1)


t = threading.Thread(target=guarded, daemon=True)
t.start()
try:
    cli.main(["gui"])
except SystemExit as e:
    assert not e.code, e.code
t.join(5)
print("WINDOW OK", flush=True)
