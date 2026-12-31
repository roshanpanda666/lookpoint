from lookpoint.core.snap import Box, SnapEngine
from sim import DEG

BUTTON = Box(500, 500, 600, 540)


def engine():
    return SnapEngine(1.0 * DEG, DEG)


def test_snaps_to_the_middle_of_a_near_button_and_not_to_a_far_one():
    s = engine().pick(620, 560, [BUTTON])
    assert (s.x, s.y) == (550, 520)
    assert engine().pick(900, 900, [BUTTON]) is None


def test_text_area_wins_unless_the_button_is_really_looked_at():
    text = Box(0, 560, 1900, 1060)
    assert engine().pick(550, 530, [text, BUTTON]).box == BUTTON
    s = engine().pick(700, 800, [text, BUTTON])
    assert s.box == text and (s.x, s.y) == (700, 800)


def test_stays_with_the_current_button_near_the_border():
    a, b, e = Box(500, 500, 560, 540), Box(560, 500, 620, 540), engine()
    assert e.pick(540, 520, [a, b]).box == a
    assert e.pick(566, 520, [a, b]).box == a
    assert e.pick(620, 520, [a, b]).box == b


def test_ignores_empty_boxes():
    assert engine().pick(500, 500, [Box(500, 500, 500, 540)]) is None


def test_sigma_follows_the_measured_error_within_limits():
    assert [SnapEngine.sigma_for(e) for e in (None, 0.1, 1.25, 9)] == [1.0, 0.55, 1.0, 2.0]
