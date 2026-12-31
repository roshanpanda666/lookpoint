"""A simulated person in front of a laptop, giving the numbers the face model would give."""
from math import atan2, degrees, hypot, radians

import numpy as np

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


def hand(pinch=0.8, pose=Pose.OTHER, x=0.5, y=0.5, size=0.2):
    return HandFrame(x, y, size, pose, pinch)
