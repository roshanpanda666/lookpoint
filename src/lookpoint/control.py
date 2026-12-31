"""What the eyes and the hand do to the mouse."""
import threading
from dataclasses import dataclass

from .core.fixation import FixationFilter, FixationTrail, History
from .core.hand import Cancel, Down, FistPause, Move, PinchAim, Up
from .core.snap import SnapEngine


@dataclass(frozen=True)
class Aim:
    """Where the user looked at one moment, and what the cursor marked then."""
    x: float
    y: float
    snap: object = None

    @property
    def point(self):
        return (self.snap.x, self.snap.y) if self.snap else (self.x, self.y)


class Held:
    """A pinch that has not been let go yet. The cursor stays with it, whatever the eyes do."""

    def __init__(self, aim, deg):
        self.start = self.at = aim.point
        self.snapper = SnapEngine(0.33 * deg, deg)  # once the user nudges, the hand aims, and it is precise
        self.snapper.radius = 0.55 * deg


class Controller:
    """The camera threads call `on_face` and `on_hand`. Positions are pixels of the calibrated monitor.

    pointer: has position(), move(x, y) and click(x, y).
    targets: returns the boxes of the controls on this monitor.
    """
    YIELD = 1500  # ms without gaze control after the user moved the mouse by hand
    AWAY = 0.2  # further outside the monitor than this share of it, the user looks elsewhere
    NUDGE_CM = 18.0  # cursor travel for a hand movement across the whole camera frame

    def __init__(self, model, width, height, px_per_cm, deg, pointer, targets=lambda: [], error_deg=None):
        self.model, self.width, self.height, self.deg = model, width, height, deg
        self.pointer, self.targets = pointer, targets
        self._filter = FixationFilter(width, height, deg)
        self._trail, self._history = FixationTrail(), History()
        self._snapper = SnapEngine(SnapEngine.sigma_for(error_deg) * deg, deg)
        self._pinch, self._fist = PinchAim(self.NUDGE_CM * px_per_cm), FistPause()
        self._held = None
        self._tracking = "no face"
        self._put, self._yield_until = None, float("-inf")
        self._now = 0.0
        self._lock = threading.RLock()

    @property
    def state(self):
        """One of: paused, pinch, mouse, no face, away, on."""
        if self._fist.paused:
            return "paused"
        if self._held:
            return "pinch"
        return "mouse" if self._now < self._yield_until else self._tracking

    def on_face(self, t, features, steady=True):
        """features: None when no face is visible. steady: False while the lids move."""
        with self._lock:
            self._now = t
            self._watch_mouse(t)
            if features is None:
                self._tracking = "no face"
                return
            if not steady:
                return
            x, y = self.model.predict(features)
            if not (-self.AWAY <= x / self.width <= 1 + self.AWAY and -self.AWAY <= y / self.height <= 1 + self.AWAY):
                self._tracking = "away"
                return
            self._tracking = "on"
            x, y = self._filter.process(x, y, t)
            self._trail.add(self._filter.fixation)
            aim = Aim(x, y, self._snapper.pick(x, y, self.targets()))
            self._history.add(t, aim)
            if not self._held and not self._fist.paused and t >= self._yield_until:
                self._move(*aim.point)

    def on_hand(self, t, hand):
        """hand: None when no hand is visible."""
        with self._lock:
            self._fist.process(hand, t)
            event = self._pinch.process(None if self._fist.paused else hand, t)
            if isinstance(event, Down):
                # What the cursor marked when the fingers touched, however late that is known.
                aim = self._history.at(self._trail.moment_meant(event.onset))
                if aim and t >= self._yield_until:
                    self._held = Held(aim, self.deg)
                    self._move(*self._held.start)
            elif self._held and isinstance(event, Move):
                sx, sy = self._held.start
                self._held.at = self._inside(sx + event.dx, sy + event.dy)
                self._move(*self._nudged_to())
            elif self._held and isinstance(event, Up):
                x, y = self._nudged_to() if event.nudged else self._held.start
                self._held = None
                self._click(x, y)
            elif isinstance(event, Cancel):
                self._held = None

    def _nudged_to(self):
        snap = self._held.snapper.pick(*self._held.at, self.targets())
        return (snap.x, snap.y) if snap else self._held.at

    def _inside(self, x, y):
        return min(max(x, 0), self.width - 1), min(max(y, 0), self.height - 1)

    def _move(self, x, y):
        to = tuple(round(v) for v in self._inside(x, y))
        if to != self._put:
            self.pointer.move(*to)
            self._put = to

    def _click(self, x, y):
        to = tuple(round(v) for v in self._inside(x, y))
        self.pointer.click(*to)
        self._put = to

    def _watch_mouse(self, t):
        """The real mouse always wins: if the pointer is not where it was put, a hand is on the mouse."""
        at = self.pointer.position()
        if self._put is not None and max(abs(at[0] - self._put[0]), abs(at[1] - self._put[1])) > 2:
            self._yield_until = t + self.YIELD
            self._held = None
        self._put = at
