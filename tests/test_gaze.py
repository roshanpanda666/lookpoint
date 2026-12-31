import json

import numpy as np
import pytest

from lookpoint import store
from lookpoint.core.calibration import CHECK, FIT, MOVE, Calibration, FixationWindow, Phase
from lookpoint.core.gaze import GazeModel, Sample
from sim import DEG, FRAME, H, PX_PER_CM, W, Person


def calibrate(person, look_elsewhere=(), move=True):
    """Plays a whole calibration. The person needs 250 ms to find each new dot."""
    c = Calibration(W, H, DEG)
    c.start()
    t, dot, since, phases, glances = 0.0, None, 0.0, [], set(look_elsewhere)
    gaze = (W / 2, H / 2)
    rest = dict(person.head)
    while c.phase is not Phase.DONE:
        if c.dot != dot:
            dot, since = c.dot, t
        if c.phase not in phases:
            phases.append(c.phase)
        if t - since > 250:
            away = c.phase is Phase.FIT and c.index in glances
            gaze = (dot[0] * 0.3 + 300, H - dot[1]) if away else dot
        s = np.sin((t - since) / 700) if c.phase is Phase.MOVE and move else 0
        k = c.index
        person.head = {**rest, "pitch": rest["pitch"] + 9 * s * (k == 0), "yaw": rest["yaw"] + 9 * s * (k == 1),
                       "z": rest["z"] + 8 * s * (k == 2), "x": rest["x"] + 4 * s * (k == 3)} if s else dict(rest)
        c.feed(person.features(*gaze), t)
        t += FRAME
    return c, phases, t


def mean_error(model, person, dots=CHECK):
    e = []
    for x, y in dots:
        p = np.median([model.predict(person.features(x * W, y * H)) for _ in range(15)], axis=0)
        e.append(np.hypot(p[0] - x * W, p[1] - y * H))
    return np.mean(e) / DEG


@pytest.fixture(scope="module")
def good():
    person = Person()
    c, phases, t = calibrate(person)
    return person, c, phases, t


def test_calibration_runs_through_and_measures_its_error(good):
    person, c, phases, t = good
    assert phases == [Phase.FIT, Phase.MOVE, Phase.CHECK]
    assert t < 100_000
    assert c.outcome.error / DEG < 0.6 and c.outcome.worst >= c.outcome.error
    assert c.outcome.still_steps == 0
    # The number it reports is the error a user then sees.
    assert mean_error(c.outcome.model, person) == pytest.approx(c.outcome.error / DEG, abs=0.4)


@pytest.mark.parametrize("change", [dict(yaw=7), dict(pitch=11), dict(z=66), dict(x=3)])
def test_moving_the_head_a_little_afterwards_is_corrected(good, change):
    _, c, _, _ = good
    person = Person(seed=7)
    person.head.update(change)
    assert mean_error(c.outcome.model, person) < 1.6


def test_moving_step_is_what_teaches_the_head(good):
    _, with_move, _, _ = good
    without, _, _ = calibrate(Person(), move=False)
    person = Person(seed=7)
    person.head["yaw"] = 7
    assert without.outcome.still_steps == len(MOVE)
    assert mean_error(without.outcome.model, person) > 2 * mean_error(with_move.outcome.model, person)


def test_a_glance_away_is_measured_again(good):
    c, phases, _ = calibrate(Person(), look_elsewhere=[4])
    assert Phase.REDO in phases
    assert c.outcome.error < good[1].outcome.error * 1.5


def test_eye_model_is_dropped_when_it_only_adds_noise():
    p = Person()
    samples = [Sample(p.features(x * W, y * H), x * W, y * H, i) for i, (x, y) in enumerate(FIT)]
    for s in samples:
        s.features[11:] = p.rng.normal(0, 3, 2)
    assert not GazeModel.fit(samples).look


def test_too_few_dots_give_no_model():
    p = Person()
    assert GazeModel.fit([Sample(p.features(9, 9), 9, 9, i) for i in range(5)]) is None


def test_window_waits_for_still_eyes_but_not_forever():
    w, rng = FixationWindow(), np.random.default_rng(1)
    t = 0
    while not w.add(np.array([rng.normal(0, .05), 0.0]), t):
        t += FRAME
    assert not w.steady and 5000 <= t < 5100


def test_saved_calibration_predicts_the_same(good, tmp_path, monkeypatch):
    person, c, _, _ = good
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert store.load() is None
    store.save(store.Saved(c.outcome.model, "cam", "eDP-1", W, H, 1.0, 1.0))
    f = person.features(700, 300)
    assert store.load().model.predict(f) == pytest.approx(c.outcome.model.predict(f))
    assert store.path().stat().st_mode & 0o777 == 0o600
    d = json.loads(store.path().read_text())
    d["model"]["wx"].pop()
    store.path().write_text(json.dumps(d))
    assert store.load() is None  # damaged


def test_dots_lie_on_the_screen_and_apart():
    for dots in (FIT, CHECK, [m[0] for m in MOVE]):
        assert all(0 < x < 1 and 0 < y < 1 for x, y in dots)
    gaps = [np.hypot((a[0] - b[0]) * W, (a[1] - b[1]) * H) for a in FIT for b in CHECK]
    assert min(gaps) > DEG
