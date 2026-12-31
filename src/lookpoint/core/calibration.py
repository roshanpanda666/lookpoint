"""The course of a calibration. It decides which dot to show; the window only draws it."""
from collections import deque
from dataclasses import dataclass
from enum import Enum
from math import hypot

import numpy as np

from .gaze import DISTANCE, PITCH, SIDEWAYS, YAW, GazeModel, Sample

# Fractions of the screen. The order jumps around on purpose: people slowly shift in their seat, and with
# dots from top to bottom the fit would mistake that for eye movement. Most lie near the edges, where gaze
# is hardest to measure.
FIT = [(.5, .5), (.27, .72), (.97, .3), (.73, .28), (.27, .28), (.5, .92), (.03, .7), (.97, .7), (.18, .04),
       (.05, .92), (.5, .08), (.73, .72), (.05, .08), (.95, .5), (.95, .08), (.95, .92), (.82, .96), (.03, .3),
       (.05, .5), (.18, .96), (.82, .04)]
# The user keeps looking here while moving the head: (dot, hint, measured number, movement that is enough).
MOVE = [((.5, .25), "nod slowly up and down", PITCH, .14),
        ((.25, .75), "turn your head slowly left and right", YAW, .14),
        ((.75, .25), "lean slowly closer and back again", DISTANCE, 8.0),
        ((.75, .75), "sway slowly to the left and to the right", SIDEWAYS, 6.0)]
# Only measure the error. The model has never seen them when they are measured.
CHECK = [(.73, .5), (.38, .2), (.62, .8), (.27, .5), (.88, .3), (.9, .88), (.1, .1)]


class FixationWindow:
    """Collects frames for one dot, and is done once the eyes have held still. Only the newest frames are
    kept, so those from before the eyes arrived drop out by themselves."""

    def __init__(self, frames=30, settle=700, timeout=5000, max_spread=0.008):
        self.frames, self.settle, self.timeout, self.max_spread = frames, settle, timeout, max_spread
        self._window, self._start, self.steady = deque(maxlen=frames), None, False

    @property
    def fill(self):
        return len(self._window) / self.frames

    def add(self, features, t):
        if self._start is None:
            self._start = t
        if t - self._start < self.settle:
            return False
        self._window.append(features)
        if len(self._window) < self.frames:
            return False
        self.steady = bool((np.std(np.array(self._window)[:, :2], axis=0) <= self.max_spread).all())
        return self.steady or t - self._start >= self.timeout

    def result(self):
        return list(self._window)


class MoveWindow:
    """Collects frames while the user looks at one dot and moves the head. The dot stays put, so whatever
    changes in the eye numbers is the effect of the pose alone."""
    SETTLE = 2500  # time to read the hint
    LEAST, TIMEOUT, BIN = 5000, 14000, 400

    def __init__(self, index, span):
        self.index, self.span = index, span
        self._bins, self._start, self._last = {}, None, 0

    def add(self, features, t):
        if self._start is None:
            self._start = t
        self._last = t - self._start - self.SETTLE
        if self._last < 0:
            return False
        self._bins.setdefault(int(self._last // self.BIN), []).append(features)
        return self.fill >= 1 or self._last >= self.TIMEOUT

    def _medians(self):
        return [np.median(b, axis=0) for b in self._bins.values() if len(b) >= 3]

    @property
    def moved(self):
        v = [m[self.index] for m in self._medians()]
        return max(v) - min(v) if v else 0.0

    @property
    def enough(self):
        return self.moved >= self.span

    @property
    def fill(self):
        return min(1.0, max(0.0, min(self._last / self.LEAST, self.moved / self.span)))

    def result(self, x, y, point, weight=4.0):
        m = self._medians()
        return [Sample(v, x, y, point, weight / len(m)) for v in m]


class Phase(Enum):
    READY = "ready"
    FIT = "fit"
    MOVE = "move"
    REDO = "redo"
    CHECK = "check"
    DONE = "done"


@dataclass(frozen=True)
class Outcome:
    model: GazeModel
    error: float  # mean over the check dots, pixels
    worst: float
    still_steps: int  # moving steps in which the user hardly moved


class Calibration:
    def __init__(self, width, height, deg):
        self.width, self.height, self.deg = width, height, deg
        self.phase, self.index = Phase.READY, 0
        self.outcome = None  # stays None when the calibration failed
        self._samples, self._checks, self._redo, self._still = [], [], [], 0
        self._model = None
        self._window = None

    def start(self):
        self._enter(Phase.FIT)

    @property
    def dots(self):
        return {Phase.FIT: FIT, Phase.MOVE: [m[0] for m in MOVE], Phase.REDO: [FIT[i] for i in self._redo],
                Phase.CHECK: CHECK}.get(self.phase, [])

    @property
    def dot(self):
        """The dot to show, pixels, or None."""
        if not self.dots:
            return None
        x, y = self.dots[self.index]
        return x * self.width, y * self.height

    @property
    def progress(self):
        return self._window.fill if self._window else 0.0

    @property
    def hint(self):
        return f"Keep looking at the dot and {MOVE[self.index][1]}." if self.phase is Phase.MOVE else None

    def feed(self, features, t):
        """features: one measurement with steady lids."""
        if self.dot is None or not self._window.add(features, t):
            return
        x, y = self.dot
        if self.phase is Phase.MOVE:
            self._still += not self._window.enough
            self._samples += self._window.result(x, y, len(FIT) + self.index)
        elif self.phase is Phase.CHECK:
            self._checks.append((x, y, self._window.result()))
        else:
            point = self.index if self.phase is Phase.FIT else self._redo[self.index]
            self._samples = [s for s in self._samples if s.point != point]
            self._samples.append(Sample(np.median(self._window.result(), axis=0), x, y, point))
        if self.index + 1 < len(self.dots):
            return self._show(self.index + 1)
        if self.phase is Phase.FIT:
            self._enter(Phase.MOVE)
        elif self.phase is Phase.MOVE:
            self._model = GazeModel.fit(self._samples)
            self._redo = [p for p in self._model.suspects(self.deg) if p < len(FIT)]
            self._enter(Phase.REDO if self._redo else Phase.CHECK)
        elif self.phase is Phase.REDO:
            self._model = GazeModel.fit(self._samples)
            self._enter(Phase.CHECK)
        else:
            self._finish()

    def _enter(self, phase):
        self.phase = phase
        self._show(0)

    def _show(self, i):
        self.index = i
        self._window = MoveWindow(*MOVE[i][2:]) if self.phase is Phase.MOVE else FixationWindow()

    def _finish(self):
        errors = []
        for x, y, frames in self._checks:
            gx, gy = np.median([self._model.predict(f) for f in frames], axis=0)
            errors.append(hypot(gx - x, gy - y))
        # The error was measured without the check dots. The model in use may then learn from them too.
        first = len(FIT) + len(MOVE)
        extra = [Sample(np.median(f, axis=0), x, y, first + i) for i, (x, y, f) in enumerate(self._checks)]
        self.outcome = Outcome(GazeModel.fit(self._samples + extra), float(np.mean(errors)), max(errors), self._still)
        self.phase = Phase.DONE
