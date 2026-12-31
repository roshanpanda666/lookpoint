"""Steady cursor from noisy gaze, and the moment a click was meant for."""
from collections import deque
from dataclasses import dataclass
from math import exp, hypot
from statistics import median


@dataclass(frozen=True)
class Fixation:
    """Where the eyes rest: the mean of the samples so far."""
    start: float
    last: float
    x: float
    y: float

    @property
    def duration(self):
        return self.last - self.start


class FixationFilter:
    """Eyes rest, then jump. While they rest, the cursor is the running mean of the fixation, so it gets
    steadier the longer it lasts. A new fixation starts as soon as the newest samples agree with each
    other but not with the mean: two samples for a big jump, up to five for a small one.

    What counts as big is measured in units of the noise, which is estimated on the way.
    """
    WINDOW = 6
    MEMORY = 600.0
    NOISE_START = 0.83  # degrees
    NOISE_FLOOR = 0.39  # degrees
    NOISE_RATE = 0.03
    MEAN_PER_SIGMA = 1.25
    OUTLIER = 2.5
    JUMPS = ((2, 3.2), (3, 2.6), (5, 2.1))  # samples, distance in units of the noise

    def __init__(self, width, height, deg, reset_gap=500):
        self.width, self.height, self.reset_gap = width, height, reset_gap
        self.floor = self.NOISE_FLOOR * deg
        self.noise = self.NOISE_START * deg
        self._recent = deque(maxlen=self.WINDOW)
        self.reset()

    def reset(self):
        self._recent.clear()
        self._n = 0
        self._cx = self._cy = 0.0
        self._start = self._last = 0.0

    @property
    def fixation(self):
        return Fixation(self._start, self._last, self._cx, self._cy) if self._n else None

    def process(self, x, y, t):
        if self._n and t - self._last > self.reset_gap:
            self.reset()
        dt = max(0.0, t - self._last) if self._n else 0.0
        self._last = t
        x, y = min(max(x, 0), self.width), min(max(y, 0), self.height)
        self._recent.append((t, x, y))
        if self._n == 0:
            return self._begin(1)
        moved = self._new_fixation()
        if moved:
            return self._begin(moved)
        self._n += 1
        dx, dy = x - self._cx, y - self._cy
        d = hypot(dx, dy)
        unit = max(self.noise, self.floor)
        self.noise += self.NOISE_RATE * (min(d, 3 * unit) / self.MEAN_PER_SIGMA - self.noise)
        # The first samples count equally. Later the mean follows a slow drift.
        a = max(1 / self._n, 1 - exp(-dt / self.MEMORY))
        # A stray sample may pull, but not harder than a normal one at the edge.
        a *= min(1.0, self.OUTLIER * unit / max(d, 1e-3))
        self._cx += a * dx
        self._cy += a * dy
        return self._cx, self._cy

    def _new_fixation(self):
        """How many of the newest samples belong to a new fixation; 0 if the eyes have not moved."""
        if self._n < 2:
            return 0
        unit = max(self.noise, self.floor)
        for k, factor in self.JUMPS:
            if len(self._recent) < k:
                break
            s = list(self._recent)[-k:]
            mx, my = median(p[1] for p in s), median(p[2] for p in s)
            dx, dy = mx - self._cx, my - self._cy
            d = hypot(dx, dy)
            limit = factor * unit
            if d <= limit:
                continue
            # Every one of them must have left in the same direction, and they must lie together.
            together = max(2.2 * unit, d / 2)
            if all(((x - self._cx) * dx + (y - self._cy) * dy) / d > limit / 2
                   and hypot(x - mx, y - my) < together for _, x, y in s):
                return k
        return 0

    def _begin(self, k):
        while len(self._recent) > k:
            self._recent.popleft()
        self._cx = sum(p[1] for p in self._recent) / k
        self._cy = sum(p[2] for p in self._recent) / k
        self._n = k
        self._start = self._recent[0][0]
        return self._cx, self._cy


class FixationTrail:
    """Remembers the last fixations and says which one a click was meant for.

    The eyes often leave a target a moment before the hand acts. A click that comes right after a jump
    therefore belongs to the place the eyes rested on before it.
    """
    KEEP = 3000
    LATE = 90  # nobody finds a target and acts on it this quickly
    RESTED = 200

    def __init__(self):
        self._past = deque()

    def add(self, f):
        """Call it with the state after every sample."""
        if self._past and self._past[-1].start == f.start:
            self._past.pop()
        self._past.append(f)
        while f.last - self._past[0].last > self.KEEP:
            self._past.popleft()

    def moment_meant(self, t):
        """When the user looked at the target of a click that began at `t`; usually `t` itself."""
        i = next((i for i in range(len(self._past) - 1, -1, -1) if self._past[i].start <= t), -1)
        if i < 1:
            return t
        now, before = self._past[i], self._past[i - 1]
        if t - now.start < self.LATE and before.duration >= self.RESTED:
            return now.start - 1
        return t

    def clear(self):
        self._past.clear()


class History:
    """What the cursor pointed at, at every recent moment."""

    def __init__(self, capacity=120):
        self._items = deque(maxlen=capacity)

    def add(self, t, item):
        self._items.append((t, item))

    def at(self, t, max_age=700):
        """What was stored at `t`, or None if there is nothing within `max_age` before it."""
        for ti, item in reversed(self._items):
            if ti <= t:
                return item if t - ti <= max_age else None
        return None

    def clear(self):
        self._items.clear()
