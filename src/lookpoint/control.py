"""What the eyes and the hand do to the mouse."""
import threading
from dataclasses import dataclass

from .core.fixation import FixationFilter, FixationTrail, History
from .core.hand import Cancel, Down, FistPause, HandMouse, Move, PinchAim, Pose, ScrollFlick, Up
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

    pointer: has position(), move(x, y), click(x, y) and scroll(clicks, down).
    targets: returns the boxes of the controls on this monitor.
    model: None for hand only. Then the hand carries the cursor, and the eyes do nothing.
    """
    YIELD = 1500  # ms without gaze control after the user moved the mouse by hand
    AWAY = 0.2  # further outside the monitor than this share of it, the user looks elsewhere
    NUDGE_CM = 18.0  # cursor travel for a pinched hand that moves across the whole camera frame
    CARRY_CM = 60.0  # the same for an open hand, in hand only

    def __init__(self, model, width, height, px_per_cm, deg, pointer, targets=lambda: [], error_deg=None,
                 scroll=True, scroll_clicks=3, sensitivity=1.0):
        self.model, self.width, self.height, self.deg = model, width, height, deg
        self.pointer, self.targets = pointer, targets
        self.gaze = model is not None
        self._px_per_cm = px_per_cm
        self._filter = FixationFilter(width, height, deg)
        self._trail, self._history = FixationTrail(), History()
        self._snapper = SnapEngine(SnapEngine.sigma_for(error_deg) * deg, deg)
        self._pinch, self._fist, self._carry = PinchAim(0), FistPause(), HandMouse(0)
        self.set_sensitivity(sensitivity)
        self._at = self._aim = None  # hand only: the cursor before snapping, and what it marks
        self._fine = SnapEngine(0.33 * deg, deg)  # a hand aims better than the eyes
        self._fine.radius = 0.55 * deg
        self.scroll = ScrollFlick(scroll_clicks, scroll)
        self._held = None
        self._tracking = "no face" if self.gaze else "no hand"
        self._put, self._yield_until = None, float("-inf")
        self._now = 0.0
        self._lock = threading.RLock()

    @property
    def state(self):
        """One of: paused, pinch, mouse, no face, away, on. In hand only: hand, no hand, elsewhere."""
        if self._fist.paused:
            return "paused"
        if self._held:
            return "pinch"
        return "mouse" if self._now < self._yield_until else self._tracking

    def set_sensitivity(self, factor):
        """How far the cursor travels when the hand moves."""
        self._pinch.gain = self.NUDGE_CM * self._px_per_cm * factor
        self._carry.gain = self.CARRY_CM * self._px_per_cm * factor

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
            if not self.gaze:  # nothing else watches the clock or the real mouse then
                self._now = t
                self._watch_mouse(t)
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
            if not self.gaze:
                self._carry_cursor(t, hand)
            flick = self.scroll.process(hand, t, self._fist.paused or self._pinch.down or t < self._yield_until)
            if flick:
                self.pointer.scroll(flick.clicks, flick.down)

    def _carry_cursor(self, t, hand):
        """Hand only: the open hand takes the cursor along. A fist, like lifting a mouse, leaves it there."""
        seen = hand is not None and hand.size >= PinchAim.MIN_SIZE
        self._tracking = "hand" if seen else "no hand"
        if not seen or hand.pose is Pose.FIST or self._fist.paused or self._pinch.down or t < self._yield_until:
            self._carry.lift()
            self._at = self._aim = None
            return
        if self._at is None:
            self._at = self.pointer.position()
            if self._at == self._inside(*self._at):
                self._aim = Aim(*self._at)
        dx, dy = self._carry.process(hand, t)
        if dx or dy:
            x, y = self._at = self._inside(self._at[0] + dx, self._at[1] + dy)
            self._aim = Aim(x, y, self._fine.pick(x, y, self.targets()))
            self._move(*self._aim.point)
        if self._aim:
            self._history.add(t, self._aim)
        else:  # nothing to click until the hand brings the cursor over
            self._tracking = "elsewhere"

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
