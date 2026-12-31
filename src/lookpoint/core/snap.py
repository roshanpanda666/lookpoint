"""Choice of the control the user most likely looks at."""
from dataclasses import dataclass
from math import erfc, hypot, log, sqrt


@dataclass(frozen=True)
class Box:
    l: float
    t: float
    r: float
    b: float

    def distance(self, x, y):
        return hypot(max(0, self.l - x, x - self.r), max(0, self.t - y, y - self.b))


@dataclass(frozen=True)
class Snap:
    box: Box
    x: float
    y: float


class SnapEngine:
    """Bayes' rule, after BayesGaze (Li et al., 2021): how likely is a gaze point here if the user means
    that control? People aim at its inner part and the gaze misses that by a normal error of `sigma`.
    A small button gets a dense, narrow peak and a large text area a thin, wide one, so a button beside
    text wins only when it is really looked at. The current choice is kept until another is clearly better.
    """
    STICKINESS = 1.0  # as a logarithm
    AIM_EDGE = 0.25  # share of a control at each side that nobody aims at

    def __init__(self, sigma, deg):
        """sigma: typical pointing error in one direction, pixels."""
        self.sigma = sigma
        self.radius = max(1.55 * deg, 1.5 * sigma)
        self.reach = 0.66 * deg
        self.center_below = 3.9 * deg  # smaller ones are clicked in the middle, larger ones where you look
        self.inset = 0.33 * deg
        self._current = None

    @staticmethod
    def sigma_for(error_deg):
        """Pointing error in one direction, in degrees, for a measured mean distance in degrees."""
        return 1.0 if not error_deg else min(max(error_deg / 1.25, 0.55), 2.0)

    def reset(self):
        self._current = None

    def pick(self, x, y, boxes):
        best, best_score = None, float("-inf")
        for b in boxes:
            sticky = b == self._current
            if b.r <= b.l or b.b <= b.t or b.distance(x, y) > self.radius + (self.reach if sticky else 0):
                continue
            score = self._density(x, b.l, b.r) + self._density(y, b.t, b.b) + (self.STICKINESS if sticky else 0)
            if score > best_score:
                best, best_score = b, score
        self._current = best
        return best and Snap(best, self._aim(x, best.l, best.r), self._aim(y, best.t, best.b))

    def _density(self, v, lo, hi):
        """Logarithm of the chance to see the gaze at `v` if the user aims between `lo` and `hi`."""
        edge = min((hi - lo) * self.AIM_EDGE, self.sigma)
        a, b = lo + edge, hi - edge
        return log(max(1e-300, _between((a - v) / self.sigma, (b - v) / self.sigma)) / (b - a))

    def _aim(self, v, lo, hi):
        if hi - lo <= self.center_below:
            return (lo + hi) / 2
        return min(hi - self.inset, max(lo + self.inset, v))


def _above(z):
    return erfc(z / sqrt(2)) / 2


def _between(a, b):
    """Share of a normal distribution between a and b, exact also far out."""
    return _above(-b) - _above(-a) if b <= 0 else _above(a) - _above(b)
