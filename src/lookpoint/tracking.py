"""Webcam frames to eye, head and hand measurements. Frames live in memory only and are overwritten."""
import fcntl
import os
import struct
import threading
import time
from dataclasses import dataclass
from math import asin, atan2
from pathlib import Path

from .offline import block_network

os.environ.setdefault("GLOG_minloglevel", "2")
block_network()  # before MediaPipe is loaded

import cv2
import mediapipe as mp
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from mediapipe.tasks.python import BaseOptions, vision

from .core.hand import HandFrame
from .core.lids import LidGate

ASSETS = Path(__file__).parent / "assets"
WIDTH, HEIGHT, FPS = 1280, 720, 30
DARK = 12  # mean brightness (0 to 255) of a covered lens


@dataclass(frozen=True)
class Camera:
    path: str
    name: str
    builtin: bool


def _captures(path):
    """Whether this node delivers pictures; webcams also have nodes for metadata only."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        cap = bytearray(104)
        fcntl.ioctl(fd, 0x80685600, cap)  # VIDIOC_QUERYCAP
        return bool(struct.unpack_from("I", cap, 88)[0] & 1)
    except OSError:
        return False
    finally:
        os.close(fd)


def cameras():
    found = []
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
        if _captures(f"/dev/{d.name}"):
            removable = d / "device/../removable"
            fixed = removable.exists() and removable.read_text().strip() == "fixed"
            found.append(Camera(f"/dev/{d.name}", (d / "name").read_text().strip(), fixed))
    return found


def choose_camera(wish=None):
    """wish: a path, a number or part of the name. Without it the built-in camera, else the first one."""
    found = cameras()
    if not found:
        raise LookupError("No webcam found.")
    if wish is None:
        return next((c for c in found if c.builtin), found[0])
    for c in found:
        if wish == c.path or f"/dev/video{wish}" == c.path or (not wish.isdigit() and wish.lower() in c.name.lower()):
            return c
    raise LookupError(f"No webcam matches '{wish}'. Found: " + ", ".join(f"{c.path} ({c.name})" for c in found))


def open_capture(path):
    c = cv2.VideoCapture(path, cv2.CAP_V4L2)
    if not c.isOpened():
        raise RuntimeError(f"Cannot open {path}. Is another program using the camera?")
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    c.set(cv2.CAP_PROP_FPS, FPS)
    c.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    return c


def model_file(name):
    f = ASSETS / name
    if not f.exists():
        raise RuntimeError(f"{name} is missing. Run scripts/fetch-models.sh first.")
    return str(f)


def _image(rgb):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


@dataclass(frozen=True)
class FaceReading:
    """features: the numbers in core/gaze.py. closed: 0 for open eyes, 1 for shut; uses the more open eye."""
    features: np.ndarray
    closed: float
    landmarks: np.ndarray
    steady: bool = True


class EyeNet:
    """BlazeGaze of WebEyeTrack. It reads a strip with both eyes and guesses the gaze point on a laptop
    screen, about -0.5 to 0.5. For the calibration these are two more numbers, not positions."""
    # Nose tip, four corners around the face, top and bottom of the band with the eyes.
    NOSE, CORNERS, TOP, BOTTOM = 4, [103, 150, 379, 332], 151, 195
    SQUARE, SIZE = 512, (512, 128)

    def __init__(self):
        self._net = Interpreter(model_file("blazegaze.tflite"), num_threads=1)
        self._net.allocate_tensors()
        inputs = self._net.get_input_details()
        self._input = next(d["index"] for d in inputs if len(d["shape"]) == 4)
        # The head pose is an input of the model too, but the calibration already measures its effect.
        place, head = [d["index"] for d in inputs if len(d["shape"]) == 2]
        self._net.set_tensor(place, np.array([[0, 0, 60]], np.float32))
        self._net.set_tensor(head, np.array([[0, 0, -1]], np.float32))
        self._output = next(d["index"] for d in self._net.get_output_details() if d["shape"][-1] == 2)

    def look(self, rgb, points):
        """points: face landmarks in pixels. Returns None if the face is turned too far."""
        corners, nose = points[self.CORNERS], points[self.NOSE]
        quad = corners + (corners - nose) * [0.4, 0.2]
        s = self.SQUARE
        to_frame = cv2.getPerspectiveTransform(np.array([[0, 0], [0, s], [s, s], [s, 0]], np.float32),
                                               quad.astype(np.float32))
        ends = np.array([[points[self.TOP], points[self.BOTTOM]]], np.float32)
        try:
            top, bottom = cv2.perspectiveTransform(ends, np.linalg.inv(to_frame))[0, :, 1]
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite([top, bottom]).all():
            return None
        start = max(0, round(float(top)))
        rows = round(float(bottom)) - start
        if rows < 5:
            return None
        k = rows / self.SIZE[1]
        to_square = np.array([[1, 0, 0], [0, k, start + k / 2 - 0.5], [0, 0, 1]])
        strip = cv2.warpPerspective(rgb, to_frame @ to_square, self.SIZE, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        self._net.set_tensor(self._input, strip[None].astype(np.float32) / 255)
        self._net.invoke()
        return self._net.get_tensor(self._output)[0].astype(float)


class FaceTracker:
    def __init__(self):
        self._face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_file("face_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        self._eyes = EyeNet()
        self._lids = LidGate()

    def detect(self, rgb, t):
        r = self._face.detect_for_video(_image(rgb), int(t))
        if not r.face_landmarks or not r.face_blendshapes or not r.facial_transformation_matrixes:
            return None
        h, w = rgb.shape[:2]
        points = np.array([(p.x * w, p.y * h) for p in r.face_landmarks[0]])
        s = {c.category_name: c.score for c in r.face_blendshapes[0]}
        look = self._eyes.look(rgb, points)
        if look is None:
            return None
        # Outer corner, inner corner, upper lid, lower lid, iris centre.
        right, left = _eye(points, 33, 133, 159, 145, 468), _eye(points, 263, 362, 386, 374, 473)
        eyes = [(right[0] - left[0]) / 2,  # outer to inner runs left to right in one eye and right to left in the other
                (right[1] + left[1]) / 2,
                (right[2] + left[2]) / 2,
                (s["eyeLookInRight"] - s["eyeLookOutRight"] - s["eyeLookInLeft"] + s["eyeLookOutLeft"]) / 2,
                (s["eyeLookUpLeft"] + s["eyeLookUpRight"] - s["eyeLookDownLeft"] - s["eyeLookDownRight"]) / 2]
        m = np.asarray(r.facial_transformation_matrixes[0])
        head = [asin(np.clip(-m[2, 0], -1, 1)), atan2(m[2, 1], m[2, 2]), atan2(m[1, 0], m[0, 0]), *m[:3, 3]]
        features = np.array([*eyes, *head, *look], float)
        if not np.isfinite(features).all():
            return None
        closed = min(s["eyeBlinkLeft"], s["eyeBlinkRight"])
        return FaceReading(features, closed, points, self._lids.steady(closed, t))

    def close(self):
        self._face.close()


def _eye(p, outer, inner, upper, lower, iris):
    """Iris position along and across the line between the eye corners, and lid opening."""
    a = p[inner] - p[outer]
    length2 = max(float(a @ a), 1e-9)
    side = 1 if a[0] >= 0 else -1  # makes "across" point down the face for both eyes

    def across(i):
        q = p[i] - p[outer]
        return side * (q[1] * a[0] - q[0] * a[1]) / length2
    return (p[iris] - p[outer]) @ a / length2, across(iris), across(lower) - across(upper)


class HandTracker:
    def __init__(self):
        self._hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_file("hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6))
        self.landmarks = None  # of the last frame, x and y from 0 to 1

    def detect(self, rgb, t):
        r = self._hand.detect_for_video(_image(rgb), int(t))
        self.landmarks = None
        if not r.hand_landmarks or not r.hand_world_landmarks:
            return None
        xyz = lambda points: np.array([(p.x, p.y, p.z) for p in points])
        self.landmarks = xyz(r.hand_landmarks[0])
        return HandFrame.of(xyz(r.hand_world_landmarks[0]), self.landmarks, rgb.shape[1] / rgb.shape[0])

    def close(self):
        self._hand.close()


class _Newest:
    """Hands the newest frame to one thread. Frames that arrive while it is busy are dropped."""

    def __init__(self):
        self._cond, self._item, self._closed = threading.Condition(), None, False

    def put(self, item):
        with self._cond:
            self._item = item
            self._cond.notify()

    def get(self):
        with self._cond:
            self._cond.wait_for(lambda: self._item is not None or self._closed)
            item, self._item = self._item, None
            return None if self._closed else item

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify()


class Engine:
    """Camera and models on their own threads. Eyes and hand come from the same frames, so a pinch and
    the gaze at that moment carry the same time.

    on_face(t, FaceReading or None), on_hand(t, HandFrame or None) and on_error(text) are called on those
    threads. Without on_hand the hand model is not loaded, and without both it only holds the camera open.

    Set keep_frame while a window shows the picture: `frame` is then the newest one, overwritten by the
    next and never kept anywhere else.
    """

    def __init__(self, path, on_face, on_hand=None, on_error=print):
        self.fps, self.brightness = 0.0, None
        self.keep_frame, self.frame = False, None
        self._path, self._on_error, self._running = path, on_error, True
        self._slots, self._threads = [], [threading.Thread(target=self._guard, args=(self._capture,), daemon=True)]
        for create, callback in ((FaceTracker, on_face), (HandTracker, on_hand)):
            if callback:
                slot = _Newest()
                self._slots.append(slot)
                self._threads.append(threading.Thread(
                    target=self._guard, args=(self._track, create, slot, callback), daemon=True))
        for t in self._threads:
            t.start()

    def stop(self):
        """Closes the camera before it returns."""
        self._running = False
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(5)
        self.frame = None

    @property
    def dark(self):
        return self.brightness is not None and self.brightness < DARK

    def _guard(self, work, *args):
        try:
            work(*args)
        except Exception as e:
            if self._running:
                self._running = False
                self._on_error(str(e) or type(e).__name__)
        finally:
            for s in self._slots:
                s.close()

    def _capture(self):
        camera = open_capture(self._path)
        try:
            last, missed = None, 0
            while self._running:
                ok, bgr = camera.read()
                t = time.monotonic() * 1000
                if not ok:
                    missed += 1
                    if missed > 10:
                        raise RuntimeError("The camera stopped delivering pictures.")
                    time.sleep(0.05)
                    continue
                missed = 0
                if last is not None:
                    now = 1000 / max(t - last, 1)
                    self.fps = now if not self.fps else self.fps + 0.05 * (now - self.fps)
                last = t
                self.brightness = float(bgr[::16, ::16].mean())
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.frame = rgb if self.keep_frame else None
                for s in self._slots:
                    s.put((t, rgb))
        finally:
            camera.release()

    def _track(self, create, slot, callback):
        tracker = create()  # a model must stay on the thread that created it
        try:
            while (item := slot.get()) is not None:
                t, rgb = item
                callback(t, tracker.detect(rgb, t))
        finally:
            tracker.close()
