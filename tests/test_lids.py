from lookpoint.core.lids import LidGate
from sim import FRAME


def test_blink_is_unsteady_and_a_long_look_down_is_not():
    g = LidGate()
    run = lambda scores, i0: [g.steady(s, (i0 + i) * FRAME) for i, s in enumerate(scores)]
    assert all(run([0.1] * 30, 0))
    assert run([0.4, 0.8, 0.5], 30) == [False] * 3
    assert all(run([0.1] * 30, 33))
    down = run([0.4] * 120, 63)
    assert not down[0] and down[-1]


def test_starts_from_the_resting_score_of_this_face_and_recovers_from_a_blink_at_the_start():
    assert LidGate().steady(0.3, 0)
    g = LidGate()
    g.steady(0.9, 0)
    for i in range(1, 30):
        g.steady(0.1, i * FRAME)
    assert not g.steady(0.5, 30 * FRAME)
