"""Eye and head measurements to a screen position, by ridge regression on calibration dots."""
from dataclasses import dataclass, field
from math import hypot

import numpy as np

# Order of the numbers in one measurement:
EYES = 5  # iris across, iris down, lid opening, look sideways, look up (the first two are positions)
HEAD = 6  # yaw, pitch, roll (radians), then x, y, z of the head from the camera (about cm)
LOOK = 2  # gaze point as the eye model sees it, across and down, in screens
TERMS = EYES + HEAD + LOOK
YAW, PITCH, SIDEWAYS, DISTANCE = EYES, EYES + 1, EYES + 3, EYES + 5

_EYE_SCALE = np.array([.02, .02, .045, .1, .12])
_LOOK_SCALE = 0.15
_ANGLE = 0.17  # 10 degrees
_SHIFT = 6.0  # cm
_NEAR = 0.15  # share of the usual distance

# Sideways and up-and-down each use only the eye numbers that carry them.
_FOR_X = [0, 1, 3, 11]
_FOR_Y = [1, 2, 4, 12]
_HEAD_TERMS = list(range(EYES, EYES + HEAD))

_LAMBDAS = (0.003, 0.01, 0.03)  # small, because a strong penalty pulls everything towards the middle
_HEAD_PENALTY = 0.05
# A change seen while the user keeps looking at one dot can only come from the head pose, so it is far
# better evidence than a difference between dots, and it has to outweigh the head penalty.
_SHIFT_GAIN = 12.0
_MARGIN = 0.3  # poses this far beyond the seen range (3 degrees, 1.8 cm) are still followed


@dataclass(frozen=True)
class Sample:
    """What was measured while the user looked at one known point. Samples of one dot share `point`."""
    features: np.ndarray
    x: float
    y: float
    point: int
    weight: float = 1.0


@dataclass
class GazeModel:
    """The effect of the head is assumed to be nil until the data show otherwise: its terms are scaled in
    real units and penalised. The part of the calibration where the user moves the head teaches it."""
    look: bool  # whether it uses the eye model's numbers
    center: np.ndarray
    distance: float
    low: np.ndarray
    high: np.ndarray
    wx: np.ndarray
    wy: np.ndarray
    cv_error: float  # mean leave-one-dot-out error, pixels
    dot_errors: dict = field(default_factory=dict)

    def predict(self, features):
        # Outside the poses seen so far the effect of the head stays at its limit instead of growing on.
        f = np.asarray(features, float)[None]
        t = _terms(f, self.center, self.distance, self.look, self.low[-1], self.high[-1])[0]
        t[_HEAD_TERMS] = np.clip(_terms(f, self.center, self.distance, self.look)[0, _HEAD_TERMS], self.low, self.high)
        return float(t @ self.wx[:-1] + self.wx[-1]), float(t @ self.wy[:-1] + self.wy[-1])

    def suspects(self, deg, most=3):
        """Dots that fit the others so badly that the user probably looked elsewhere; worst first."""
        if len(self.dot_errors) < 8:
            return []
        limit = max(2.5 * sorted(self.dot_errors.values())[len(self.dot_errors) // 2], 1.9 * deg)
        bad = [p for p, e in self.dot_errors.items() if e > limit]
        return sorted(bad, key=lambda p: -self.dot_errors[p])[:most]

    def to_json(self):
        arrays = {k: getattr(self, k).tolist() for k in ("center", "low", "high", "wx", "wy")}
        return dict(look=self.look, distance=self.distance, cv_error=self.cv_error, **arrays)

    @staticmethod
    def from_json(d):
        d = {k: np.array(v, float) if isinstance(v, list) else v for k, v in d.items()}
        m = GazeModel(**d)
        sizes = [len(a) for a in (m.center, m.low, m.high, m.wx, m.wy)]
        if sizes != [TERMS, HEAD, HEAD, TERMS + 1, TERMS + 1]:
            raise ValueError("calibration has the wrong size")
        return m

    @staticmethod
    def fit(samples):
        """Fits with the eye model's numbers and without, and keeps what predicts left-out dots better.
        Returns None if there are too few dots."""
        if len({s.point for s in samples}) < 8:
            return None
        return min((_fit(samples, look) for look in (True, False)), key=lambda m: m.cv_error)


def _terms(f, center, distance, look, near_low=-10.0, near_high=10.0):
    near = np.clip((-f[:, DISTANCE] / distance - 1) / _NEAR, near_low, near_high)
    r = (1 + near * _NEAR)[:, None]  # an angle moves the gaze point further from further away
    d = f - center
    t = np.zeros((len(f), TERMS))
    t[:, :EYES] = d[:, :EYES] / _EYE_SCALE * r
    t[:, 5:7] = d[:, 5:7] / _ANGLE * r
    t[:, 7] = d[:, 7] / _ANGLE
    t[:, 8:10] = d[:, 8:10] / _SHIFT
    t[:, 10] = near
    if look:
        t[:, 11:] = d[:, 11:] / _LOOK_SCALE * r
    return t


def _fit(samples, look):
    f = np.array([s.features for s in samples], float)
    weight = np.array([s.weight for s in samples], float)
    center = np.average(f, axis=0, weights=weight)
    distance = -center[DISTANCE]
    terms = _terms(f, center, distance, look)

    # Every dot gives its mean. Dots with several samples also give each deviation from that mean.
    dots, shifts, owner = [], [], []
    for p in sorted({s.point for s in samples}):
        ix = [i for i, s in enumerate(samples) if s.point == p]
        mean = np.average(terms[ix], axis=0, weights=weight[ix])
        dots.append((p, mean, samples[ix[0]].x, samples[ix[0]].y, weight[ix].sum()))
        if len(ix) > 1:
            root = np.sqrt(weight[ix] * _SHIFT_GAIN)[:, None]
            shifts.append((terms[ix] - mean) * root)
            owner += [p] * len(ix)
    points = np.array([d[0] for d in dots])
    means = np.array([d[1] for d in dots])
    targets = np.array([d[2:4] for d in dots])
    weights = np.array([d[4] for d in dots])
    shifts = np.concatenate(shifts) if shifts else np.zeros((0, TERMS))
    owner = np.array(owner)

    def solve(lam, without=None):
        keep, moved = points != without, shifts[owner != without] if len(shifts) else shifts
        w = weights[keep]
        out = []
        for axis, eye in ((0, _FOR_X), (1, _FOR_Y)):
            used = np.array(sorted(eye + _HEAD_TERMS))
            z, y = means[keep][:, used], targets[keep][:, axis]
            mean, middle = np.average(z, axis=0, weights=w), np.average(y, weights=w)
            z = (z - mean) * np.sqrt(w)[:, None]
            penalty = np.where(np.isin(used, _HEAD_TERMS), _HEAD_PENALTY, lam) * w.sum()
            a = z.T @ z + moved[:, used].T @ moved[:, used] + np.diag(penalty)
            b = np.linalg.solve(a, z.T @ ((y - middle) * np.sqrt(w)))
            full = np.zeros(TERMS + 1)
            full[used], full[-1] = b, middle - b @ mean
            out.append(full)
        return out

    def errors(lam):
        result = {}
        for p, mean, x, y, _ in dots:
            wx, wy = solve(lam, without=p)
            result[int(p)] = hypot(mean @ wx[:-1] + wx[-1] - x, mean @ wy[:-1] + wy[-1] - y)
        return result

    tried = {lam: errors(lam) for lam in _LAMBDAS}
    lam = min(tried, key=lambda k: sum(tried[k].values()))
    head = terms[:, _HEAD_TERMS]
    return GazeModel(look, center, float(distance), head.min(0) - _MARGIN, head.max(0) + _MARGIN,
                     *solve(lam), float(np.mean(list(tried[lam].values()))), tried[lam])
