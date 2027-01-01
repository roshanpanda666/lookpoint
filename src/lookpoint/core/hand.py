"""Hand poses, the pinch, the index flick, and what they do."""
from collections import deque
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
    index: the index fingertip seen from its knuckle, in palm lengths and along the axes of the palm, so it
    says what the finger does, however the hand is held, moved or turned. others: the same for the middle of
    ring and little finger. turn: the matrix from those axes to the picture's (right, down, away).
    """
    x: float
    y: float
    size: float
    pose: Pose
    pinch: float  # thumb to index distance divided by palm length
    aspect: float = 16 / 9
    index: tuple = (0.0, 0.0, 0.0)
    others: tuple = (0.0, 0.0, 0.0)
    turn: tuple | None = None  # None if the palm cannot be measured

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
                         pose_of(world), float(np.linalg.norm(p[4] - p[8]) / palm), aspect, *_fingers(world))


def _fingers(world):
    """The last three fields of HandFrame."""
    wrist, knuckle, little = world[0], world[5], world[17]
    along = (knuckle + little) / 2 - wrist
    out = np.cross(knuckle - wrist, little - wrist)
    size = np.linalg.norm(world[9] - wrist)
    if not np.isfinite(world).all() or min(np.linalg.norm(along), size) < 1e-6 or np.linalg.norm(out) < 1e-9:
        return (0.0,) * 3, (0.0,) * 3, None
    along, out = along / np.linalg.norm(along), out / np.linalg.norm(out)
    turn = np.column_stack([np.cross(along, out), along, out])
    place = lambda tip, base: tuple(((tip - base) @ turn / size).tolist())
    return (place(world[8], knuckle), place((world[16] + world[20]) / 2, (world[13] + little) / 2),
            tuple(map(tuple, turn.tolist())))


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


class HandMouse:
    """Carrying the hand moves the cursor, like a mouse on a desk. This is for hand only, without the eyes.
    `lift` is lifting that mouse: the hand can then go back without taking the cursor along."""
    JITTER = 0.002  # share of the frame width; a resting hand trembles less than this

    def __init__(self, gain):
        """gain: pixels for a movement across the whole camera frame."""
        self.gain = gain
        self._fx, self._fy = OneEuro(1.0, 8.0), OneEuro(1.0, 8.0)
        self._last = None

    def lift(self):
        self._last = None

    def process(self, hand, t):
        """Returns how many pixels to the right and down the cursor should go now."""
        x, y = hand.x, hand.y / hand.aspect
        if self._last is None:
            self._fx.reset()
            self._fy.reset()
            self._ox, self._oy = self._fx.filter(x, 0), self._fy.filter(y, 0)
            self._last = t
            return 0.0, 0.0
        dt, self._last = (t - self._last) / 1000, t
        dx, dy = self._fx.filter(x, dt) - self._ox, self._fy.filter(y, dt) - self._oy
        far = hypot(dx, dy)
        if far <= self.JITTER:
            return 0.0, 0.0
        k = 1 - self.JITTER / far
        self._ox += dx * k
        self._oy += dy * k
        return dx * k * self.gain, dy * k * self.gain


@dataclass(frozen=True)
class Scroll:
    """One flick of the index finger. clicks: how many steps of the wheel it is worth."""
    down: bool
    clicks: int


class ScrollFlick:
    """Flicking the index finger down scrolls down, flicking it up scrolls up.

    Only what the finger does on the hand counts (see HandFrame.index), so carrying, turning or tilting the
    whole hand does nothing. A flick counts when its stroke ends, because the first half of a pinch or a
    fist looks just the same: those end with the fingers closed, and then it was no flick.

    Afterwards the finger has to come back to where it started. That way back never scrolls, however late
    it comes, up to STAY. The same way can be flicked again at once, the other way after a short rest.
    """
    TRAVEL = 0.25  # palm lengths the tip must go up or down
    WINDOW = 200  # ms it may take for that; slower is no flick
    UPRIGHT = 1.5  # a flick goes this much more up or down than across the palm
    ALONE = 0.6  # if ring and little finger go this share of the way, too, the whole hand opens or closes
    GROWS = 0.03  # palm lengths per frame; a stroke that grows less has ended
    QUIET = 0.09  # palm lengths; a finger that stays within this rests
    SETTLE = 150  # ms of rest before the first flick, and before one the other way
    BACK = 0.2  # the finger is back when it is this close to where the flick began; must be below TRAVEL
    STAY = 1500  # ms; a finger that rests this long after a flick has found a new place to start from
    GAP = 150  # ms without a hand, which a fast finger causes by its blur, that do not matter
    APART = PinchDetector.OPEN  # thumb and index closer than this: that is a pinch, not a flick

    def __init__(self, clicks=3, enabled=True):
        """clicks: wheel steps per flick, the speed of the scrolling."""
        self.clicks, self.enabled = clicks, enabled
        self._last = NEVER
        self._seen = deque()  # (t, hand) of the last WINDOW ms
        self.reset()

    def reset(self):
        """Forgets everything. The finger has to rest before the next flick."""
        self._seen.clear()
        self._state = "unrested"  # then ready, out (flicked) and back (may flick the same way again)
        self._rest = self._stroke = None
        self._way, self._home, self._peak = 0, None, 0.0

    def process(self, hand, t, busy=False):
        """hand: None when none is visible. busy: nothing may scroll now, for example during a pinch.
        Returns a Scroll, once per flick."""
        if busy or not self.enabled or t - self._last > self.GAP or (hand and not self._usable(hand)):
            self.reset()
        if hand is None or busy or not self.enabled or not self._usable(hand):
            return None
        self._last = t
        rested = self._rested(hand, t)
        if self._state == "unrested" and rested >= self.SETTLE:
            self._become("ready")
        elif self._state == "out":
            out = self._moved(self._home, hand)[1] * self._way
            self._peak = max(self._peak, out)
            if out <= min(self._peak / 2, self.BACK):
                self._become("back")
            elif rested >= self.STAY:
                self._become("ready")
        elif self._state == "back" and rested >= self.SETTLE:
            self._become("ready")
        if self._state in ("unrested", "out"):
            return None
        return self._flick(hand, t)

    def _flick(self, hand, t):
        if self._stroke:
            start, way, length = self._stroke
            now = self._moved(start, hand)[1] * way
            if now > length + self.GROWS:
                self._stroke = start, way, now
                return None
            self._stroke = None
            self._become("out")
            self._way, self._home, self._peak = way, start, length
            return Scroll(way > 0, self.clicks)
        while self._seen and self._seen[0][0] < t - self.WINDOW:
            self._seen.popleft()
        for _, start in self._seen:
            dx, dy = self._moved(start, hand)
            if abs(dy) < self.TRAVEL or abs(dy) < self.UPRIGHT * abs(dx):
                continue
            if abs(self._moved(start, hand, "others")[1]) >= self.ALONE * abs(dy):
                continue
            way = 1 if dy > 0 else -1
            if self._state == "ready" or way == self._way:
                self._stroke = start, way, abs(dy)
                break
        self._seen.append((t, hand))
        return None

    def _become(self, state):
        self._state = state
        self._seen.clear()

    def _usable(self, hand):
        return hand.size >= PinchAim.MIN_SIZE and hand.pose is Pose.OTHER and hand.pinch >= self.APART \
            and hand.turn is not None

    def _rested(self, hand, t):
        """For how long the finger has kept its place, ms."""
        if self._rest is None or hypot(*self._moved(self._rest[1], hand)) > self.QUIET:
            self._rest = t, hand
        return t - self._rest[0]

    @staticmethod
    def _moved(start, hand, finger="index"):
        """Where the tip is now, compared to where the hand would have taken it if the finger had kept its
        shape: across the palm, and down in the picture, in palm lengths."""
        d = [b - a for a, b in zip(getattr(start, finger), getattr(hand, finger))]
        return d[0], sum(r * v for r, v in zip(hand.turn[1], d))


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
