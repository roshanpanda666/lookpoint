import numpy as np
import pytest

from lookpoint.core.fixation import Fixation, FixationFilter, FixationTrail, History
from sim import DEG, FRAME, H, W


def noisy(rng, x, y, n, t0, sigma):
    return [(x + rng.normal(0, sigma), y + rng.normal(0, sigma), t0 + i * FRAME) for i in range(n)]


@pytest.mark.parametrize("sigma", [20, 45, 90])
def test_resting_eyes_give_a_much_steadier_cursor(sigma):
    f, rng = FixationFilter(W, H, DEG), np.random.default_rng(3)
    out = np.array([f.process(*s) for s in noisy(rng, 900, 500, 90, 0, sigma)])
    assert np.hypot(*(out[-1] - (900, 500))) < sigma
    assert np.abs(np.diff(out[30:], axis=0)).mean() < sigma / 8


def test_a_large_jump_arrives_within_three_frames():
    f, rng = FixationFilter(W, H, DEG), np.random.default_rng(4)
    for s in noisy(rng, 400, 300, 40, 0, 20):
        f.process(*s)
    out = [f.process(*s) for s in noisy(rng, 1400, 800, 3, 40 * FRAME, 20)]
    assert np.hypot(out[-1][0] - 1400, out[-1][1] - 800) < 60
    assert f.fixation.start == 40 * FRAME


def test_one_stray_sample_does_not_move_the_cursor_far():
    f, rng = FixationFilter(W, H, DEG), np.random.default_rng(5)
    for s in noisy(rng, 900, 500, 30, 0, 20):
        f.process(*s)
    x, y = f.process(1700, 100, 30 * FRAME)
    assert np.hypot(x - 900, y - 500) < 30


def test_a_gap_starts_over():
    f = FixationFilter(W, H, DEG)
    f.process(100, 100, 0)
    assert f.process(1000, 900, 600) == (1000, 900)


def test_late_click_belongs_to_the_fixation_before():
    trail = FixationTrail()
    trail.add(Fixation(0, 500, 100, 100))
    trail.add(Fixation(530, 700, 900, 900))
    assert trail.moment_meant(560) == 529  # the eyes had just left
    assert trail.moment_meant(690) == 690  # rested long enough on the new place
    assert trail.moment_meant(300) == 300


def test_history_finds_the_past_and_forgets_old_things():
    h = History()
    h.add(100, "a")
    h.add(200, "b")
    assert h.at(150) == "a" and h.at(200) == "b" and h.at(90) is None and h.at(1000) is None
