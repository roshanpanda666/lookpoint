"""A simulated person in front of a laptop, giving the numbers the face model would give."""
from math import atan2, degrees, hypot, radians

import numpy as np

from lookpoint.core.calibration import Phase
from lookpoint.core.hand import HandFrame, Pose

W, H, PX_PER_CM, DEG = 1920, 1080, 55.8, 58.0
FRAME = 1000 / 30


class Person:
    """head: yaw and pitch in degrees, x, y, z in cm from the camera, which sits on top of the screen."""

    def __init__(self, noise=0.3, seed=1):
        self.noise = noise  # degrees, per frame
        self.rng = np.random.default_rng(seed)
        self.head = dict(yaw=0.0, pitch=5.0, x=0.0, y=-4.0, z=60.0)

    def features(self, x, y):
        """Looking at pixel x, y."""
        h = self.head
        right, down = (x - W / 2) / PX_PER_CM, y / PX_PER_CM + 1
        across = degrees(atan2(right - h["x"], h["z"]))
        below = degrees(atan2(down + h["y"], hypot(h["z"], right - h["x"])))
        n = lambda size=1.0: self.rng.normal(0, self.noise * size)
        eye_x, eye_y = across - h["yaw"] + n(), below - h["pitch"] + n(1.3)
        eyes = [0.007 * eye_x, 0.0065 * eye_y - 0.05, 0.32 - 0.006 * eye_y + 0.002 * n(),
                0.028 * eye_x + 0.02 * n(), -0.03 * eye_y + 0.02 * n()]
        look = [(across + n(3)) / 35, (below + n(3)) / 22 - 0.5]
        pose = [radians(h["yaw"]), radians(h["pitch"]), 0.01, h["x"], h["y"], -h["z"]]
        return np.array([*eyes, *(p + self.rng.normal(0, .002) for p in pose), *look])

    def calibrate(self, run, t, rest, look):
        """What the camera sees while this person does what the calibration `run` asks for."""
        self.head = dict(rest)
        if run and run.phase is Phase.MOVE:
            key, size = [("pitch", 9), ("yaw", 9), ("z", 8), ("x", 4)][run.index]
            self.head[key] += size * np.sin(t / 700)
        return self.features(*((run.dot if run else None) or look))


UPRIGHT = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def hand(pinch=0.8, pose=Pose.OTHER, x=0.5, y=0.5, size=0.2, tip_x=0.0, tip_y=0.0, others=0.0):
    """tip_x, tip_y: the index fingertip, in palm lengths. others: how far ring and little finger went down."""
    return HandFrame(x, y, size, pose, pinch, 16 / 9, (tip_x, tip_y, 0.0), (0.0, others, 0.0), UPRIGHT)


def turned(pitch=0.0, yaw=0.0, roll=0.0):
    """pitch: the fingers lean towards the camera. roll: they lean sideways. Degrees."""
    (cp, cy, cr), (sp, sy, sr) = np.cos(np.radians([pitch, yaw, roll])), np.sin(np.radians([pitch, yaw, roll]))
    return (np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]))


def jointed_hand(index=15.0, others=35.0, turn=(0, 0, 0), x=0.5, y=0.7, thumb=0.0, noise=0.0, rng=None):
    """A hand with joints, palm to the camera, measured by the real code from its 21 landmarks.

    index, others: how far each joint of the fingers is bent, degrees. turn: pitch, yaw and roll of the whole
    hand. thumb: 0 for a thumb held apart, 1 for one that touches the index fingertip.
    """
    p = np.zeros((21, 3))
    knuckles = [(0.27, -0.95), (0.0, -1.0), (-0.2, -0.93), (-0.38, -0.82)]
    for f, (across, up) in enumerate(knuckles):
        at, angle = np.array([across, up, 0.0]), 0.0
        p[5 + 4 * f] = at
        for joint, length in enumerate((0.45, 0.27, 0.22)):
            angle += np.radians(index if f == 0 else others)
            at = at + length * np.array([0, -np.cos(angle), -np.sin(angle)])
            p[6 + 4 * f + joint] = at
    p[1:4] = (0.3, -0.2, 0), (0.55, -0.4, 0), (0.7, -0.6, -0.1)
    p[4] = (1 - thumb) * np.array([0.85, -0.8, -0.1]) + thumb * p[8]
    p = p @ turned(*turn).T
    if noise:
        p += rng.normal(0, noise, p.shape)
    aspect, size = 16 / 9, 0.2
    return HandFrame.of(p * 0.09, np.array([x, y, 0]) + p * size / np.array([aspect, 1, aspect]), aspect)
