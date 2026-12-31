"""Hand poses, the pinch, and what a pinch does."""
from dataclasses import dataclass
from enum import Enum
from math import hypot, pi

import numpy as np

NEVER = float("-inf")


class Pose(Enum):
    FIST = "fist"  # all four fingers curled in; a thumbs-up counts too
    OPEN = "open"  # all four fingers straight; a relaxed, slightly bent hand is OTHER
    OTHER = "other"


# Measured by the phone app on sample photos. Fists give 0.60 to 0.83 on every finger. The least straight
# finger gives 1.19 to 1.23 in relaxed hands and 1.36 up in flat palms.
CURLED, STRAIGHT = 0.9, 1.29
TIPS, JOINTS = [8, 12, 16, 20], [6, 10, 14, 18]


def pose_of(world):
    """world: 21 hand landmarks (x, y, z) in a metric unit."""
    far = np.linalg.norm(world - world[0], axis=1)
    if (far[JOINTS] < 1e-6).any():
        return Pose.OTHER
    ratio = far[TIPS] / far[JOINTS]
    return Pose.FIST if (ratio < CURLED).all() else Pose.OPEN if (ratio > STRAIGHT).all() else Pose.OTHER


@dataclass(frozen=True)
class HandFrame:
    """One camera frame of the hand.

    x, y: the wrist, 0 to 1 across the frame, x growing towards the user's right. The wrist stays where
    it is while the fingers pinch. size: palm length as a share of the frame height; small is far away.
    """
    x: float
    y: float
    size: float
    pose: Pose
    pinch: float  # thumb to index distance divided by palm length
    aspect: float = 16 / 9

    @staticmethod
    def of(world, image, aspect):
        """image: the landmarks with x and y from 0 to 1 over the frame, z on the scale of x. The webcam
        sees the user's right on its left, hence the mirroring."""
        p = image * np.array([aspect, 1, aspect])  # frame heights, so distances are true in every direction
        flat = lambda a, b: hypot(*(p[a] - p[b])[:2])
        palm = np.linalg.norm(p[0] - p[9])
        if not np.isfinite(p).all() or palm < 1e-6:
            return None
        # A hand tilted at the camera looks short but keeps its width, so take the larger one.
        return HandFrame(1 - float(image[0, 0]), float(image[0, 1]), max(flat(0, 9), flat(5, 17)),
                         pose_of(world), float(np.linalg.norm(p[4] - p[8]) / palm), aspect)


class PinchDetector:
    """Thumb-to-index distance to pinches. A pinch needs an open hand first and must last `CONFIRM`.
    It fires once; the fingers must part before the next one."""
    CLOSE, OPEN = 0.3, 0.4
    CLEAR, SPARSE = 0.2, 50  # after a gap this long in the frames, one frame this clear is enough
    MIN_OPEN, CONFIRM, COOLDOWN = 60, 50, 400

    def __init__(self, max_lost=250):
        self.max_lost = max_lost
        self._state, self._since = "none", 0.0
        self._seen = self._fired = NEVER

    @property
    def pinched(self):
        return self._state in ("closing", "held")

    def process(self, ratio, t):
        """ratio: None when no hand is visible. Returns when the fingers first touched, once per pinch."""
        gap = t - self._seen
        if gap > self.max_lost:
            self._state = "none"
        if ratio is None:
            return None
        self._seen = t
        is_open, closed = ratio >= self.OPEN, ratio <= self.CLOSE
        if self._state in ("none", "held"):
            if is_open:
                self._enter("opening", t)
        elif self._state == "opening":
            if closed:
                self._state = "held"
            elif t - self._since >= self.MIN_OPEN:
                self._state = "armed"
        elif self._state == "armed":
            if closed:
                self._enter("closing", t)
                if ratio <= self.CLEAR and gap >= self.SPARSE:
                    return self._confirm(t)
        elif is_open:
            self._enter("opening", t)
        elif closed and t - self._since >= self.CONFIRM:
            return self._confirm(t)
        return None

    def _confirm(self, t):
        self._state = "held"
        if t - self._fired < self.COOLDOWN:
            return None
        self._fired = t
        return self._since

    def _enter(self, state, t):
        self._state, self._since = state, t


class OneEuro:
    """Heavy smoothing while still, light smoothing while moving fast."""

    def __init__(self, min_cutoff=1.0, beta=0.01):
        self.min_cutoff, self.beta = min_cutoff, beta
        self.reset()

    def reset(self):
        self._x, self._dx = None, 0.0

    def filter(self, value, dt):
        if self._x is None:
            self._x = value
        elif dt > 0:
            alpha = lambda cutoff: 1 / (1 + 1 / (2 * pi * cutoff * dt))
            self._dx += alpha(1.0) * ((value - self._x) / dt - self._dx)
            self._x += alpha(self.min_cutoff + self.beta * abs(self._dx)) * (value - self._x)
        return self._x


@dataclass(frozen=True)
class Down:
    onset: float  # when the fingers touched


@dataclass(frozen=True)
class Move:
    dx: float  # how far the cursor should be from where it was locked, pixels
    dy: float


@dataclass(frozen=True)
class Up:
    nudged: bool


class Cancel:
    """The hand was lost or became a fist. Nothing should be clicked."""


class PinchAim:
    """The moment the fingers touch, the cursor locks, so the eyes are free. Letting go clicks. Moving the
    hand first nudges the cursor, which reaches small targets that gaze alone would miss."""
    MIN_SIZE = 0.08  # smaller hands belong to someone in the background
    APPEAR = 250  # a hand that just came into view cannot pinch yet
    SETTLE = 180  # closing the fingers jerks the hand; movement counts from here on
    DEAD_ZONE = 0.025  # movement this small is jitter, as a share of the frame width
    MAX_LOST = 250

    def __init__(self, gain):
        """gain: pixels for a movement across the whole camera frame."""
        self.gain = gain
        self.down = False
        self._pinch = PinchDetector(self.MAX_LOST)
        self._seen = self._appeared = NEVER
        self._fx, self._fy = OneEuro(), OneEuro()

    def process(self, hand, t):
        """hand: None when no hand is visible. Call it for those frames too."""
        f = hand if hand and hand.pose is not Pose.FIST and hand.size >= self.MIN_SIZE else None
        lost = t - self._seen > self.MAX_LOST
        if lost:
            self._appeared = t
        if f:
            self._seen = t
        onset = self._pinch.process(f and f.pinch, t)
        if self.down:
            if lost:
                self.down = False
                return Cancel()
            if f is None:
                return None
            if not self._pinch.pinched:
                self.down = False
                return Up(self._nudged)
            return self._nudge(f, t)
        if onset is None or onset - self._appeared < self.APPEAR:
            return None
        self.down, self._nudged, self._onset, self._origin, self._last = True, False, onset, None, t
        return Down(onset)

    def _nudge(self, f, t):
        if t - self._onset < self.SETTLE:
            return None
        if self._origin is None:
            self._start_from(f, t)
        dt, self._last = (t - self._last) / 1000, t
        mx = self._fx.filter(f.x - self._origin.x, dt)
        my = self._fy.filter((f.y - self._origin.y) / f.aspect, dt)
        if not self._nudged:
            if hypot(mx, my) >= self.DEAD_ZONE:
                self._nudged = True
                self._start_from(f, t)  # so that leaving the dead zone does not make the cursor jump
            return None
        return Move(mx * self.gain, my * self.gain)

    def _start_from(self, f, t):
        self._origin, self._last = f, t
        self._fx.reset()
        self._fy.reset()


class FistPause:
    """Holding a fist pauses, holding an open palm resumes."""
    FIST, PALM = 500, 300
    MAX_GAP = 250

    def __init__(self):
        self.paused = False
        self._pose, self._since, self._seen = None, 0.0, NEVER

    def process(self, hand, t):
        if hand is None or hand.size < PinchAim.MIN_SIZE:
            return
        if hand.pose is not self._pose or t - self._seen > self.MAX_GAP:
            self._pose, self._since = hand.pose, t
        self._seen = t
        held = t - self._since
        if hand.pose is Pose.FIST and held >= self.FIST:
            self.paused = True
        elif hand.pose is Pose.OPEN and held >= self.PALM:
            self.paused = False
