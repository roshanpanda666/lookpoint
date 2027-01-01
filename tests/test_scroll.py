"""The scroll gesture: a flick of the index finger, and all the things that must not be one."""
import numpy as np
import pytest

from lookpoint.core.hand import Pose, Scroll, ScrollFlick
from sim import FRAME, hand, jointed_hand

STILL = [hand()] * 10  # a hand in view, fingers apart, not moving


def play(flick, frames, t=0.0):
    """Feeds hands at camera speed; returns [(time, event)]."""
    out = []
    for h in frames:
        e = flick.process(h, t)
        if e:
            out.append((t, e))
        t += FRAME
    return out


def stroke(fro, to, frames=4, axis="tip_y", **kw):
    """One movement of the fingertip, from `fro` to `to` in palm lengths."""
    step = (to - fro) / frames
    return [hand(**{axis: fro + step * (i + 1)}, **kw) for i in range(frames)]


def test_flicking_the_index_down_scrolls_down():
    (_, event), = play(ScrollFlick(), STILL + stroke(0, 0.4) + STILL)
    assert event == Scroll(down=True, clicks=3)


def test_flicking_the_index_up_scrolls_up():
    (_, event), = play(ScrollFlick(), STILL + stroke(0, -0.4) + STILL)
    assert event == Scroll(down=False, clicks=3)


def test_the_way_back_does_not_scroll_back():
    events = play(ScrollFlick(), STILL + stroke(0, 0.4) + stroke(0.4, 0) + [hand()] * 12)
    assert [e.down for _, e in events] == [True]


def test_flicking_twice_scrolls_twice():
    frames = STILL + stroke(0, 0.4) + stroke(0.4, 0) + [hand()] * 12 + stroke(0, 0.4) + STILL
    assert [e.down for _, e in play(ScrollFlick(), frames)] == [True, True]


def test_the_speed_setting_gives_longer_steps():
    (_, event), = play(ScrollFlick(clicks=7), STILL + stroke(0, 0.4) + STILL)
    assert event.clicks == 7


def test_the_switch_turns_it_off():
    assert play(ScrollFlick(enabled=False), STILL + stroke(0, 0.4) + STILL) == []


def test_moving_the_whole_hand_does_not_scroll():
    """The wrist crosses the picture while the finger keeps its place on the hand."""
    frames = [hand(x=0.2 + 0.03 * i, y=0.1 + 0.04 * i) for i in range(20)]
    assert play(ScrollFlick(), STILL + frames) == []


def test_a_slow_curl_does_not_scroll():
    """Bending the finger over a second, and leaving it bent."""
    assert play(ScrollFlick(), STILL + stroke(0, 0.6, 30) + [hand(tip_y=0.6)] * 8) == []


def test_a_pinching_hand_does_not_scroll():
    frames = [hand(0.15)] * 10 + stroke(0, 0.4, pinch=0.15) + [hand(0.15)] * 10
    assert play(ScrollFlick(), frames) == []


@pytest.mark.parametrize("pose", [Pose.FIST, Pose.OPEN])
def test_a_fist_or_an_open_palm_does_not_scroll(pose):
    frames = [hand(pose=pose)] * 10 + stroke(0, 0.4, pose=pose) + [hand(pose=pose)] * 10
    assert play(ScrollFlick(), frames) == []


def test_a_hand_in_the_background_does_not_scroll():
    frames = [hand(size=0.05)] * 10 + stroke(0, 0.4, size=0.05) + [hand(size=0.05)] * 10
    assert play(ScrollFlick(), frames) == []


@pytest.mark.parametrize("upright", [0.0, 1.0])
def test_a_sideways_or_slanted_stroke_does_not_scroll(upright):
    """Wiping sideways, and a stroke at 45 degrees: a flick has to be mostly up or down."""
    frames = [hand(tip_x=0.1 * i, tip_y=0.1 * i * upright) for i in range(1, 8)]
    assert play(ScrollFlick(), STILL + frames) == []


def test_losing_the_hand_in_the_middle_does_not_scroll():
    frames = STILL + stroke(0, 0.2, 2) + [None] * 8 + stroke(0.2, 0.4, 2) + [hand(tip_y=0.4)] * 8
    assert play(ScrollFlick(), frames) == []


def test_two_blurred_pictures_in_the_middle_do_not_matter():
    frames = STILL + stroke(0, 0.1, 1) + [None] * 2 + stroke(0.3, 0.4, 1) + STILL
    assert len(play(ScrollFlick(), frames)) == 1


def test_a_long_gap_in_the_pictures_does_not_scroll():
    """What the finger did a second ago says nothing about now."""
    f = ScrollFlick()
    assert f.process(hand(), 0) is None
    assert f.process(hand(tip_y=0.5), 1000) is None


def test_nothing_happens_without_a_hand():
    assert play(ScrollFlick(), [None] * 20) == []


@pytest.mark.parametrize("wait", [0, 5, 12, 30])
def test_the_way_back_never_scrolls_however_late_it_comes(wait):
    frames = STILL + stroke(0, 0.5) + [hand(tip_y=0.5)] * wait + stroke(0.5, 0) + STILL * 2
    assert [e.down for _, e in play(ScrollFlick(), frames)] == [True]


def test_quick_flicks_in_a_row_all_scroll_the_same_way():
    frames = STILL + (stroke(0, 0.5) + stroke(0.5, 0)) * 5 + STILL
    assert [e.down for _, e in play(ScrollFlick(), frames)] == [True] * 5


def test_down_then_after_a_rest_up():
    frames = STILL + stroke(0, 0.5) + stroke(0.5, 0) + STILL + stroke(0, -0.5) + stroke(-0.5, 0) + STILL
    assert [e.down for _, e in play(ScrollFlick(), frames)] == [True, False]


@pytest.mark.parametrize("frames", [3, 5, 7])
def test_the_fingers_of_a_click_do_not_scroll(frames):
    """Index meets thumb and leaves it again: the same strokes as a flick, but they end or begin closed."""
    def go(a, b):
        return [hand(a + (b - a) * (i + 1) / frames, tip_y=0.65 * (0.8 - a - (b - a) * (i + 1) / frames))
                for i in range(frames)]
    assert play(ScrollFlick(), STILL + go(0.8, 0.1) + [hand(0.1, tip_y=0.45)] * 4 + go(0.1, 0.8) + STILL) == []


@pytest.mark.parametrize("closed", [Pose.FIST, Pose.OTHER])
def test_closing_and_opening_the_whole_hand_does_not_scroll(closed):
    """Also when the model does not call it a fist: all fingers go the same way."""
    bent = [hand(tip_y=0.7, others=0.7, pose=closed)] * 10
    close = [hand(tip_y=0.14 * i, others=0.14 * i) for i in range(1, 5)]
    assert play(ScrollFlick(), STILL + close + bent + close[::-1] + STILL) == []


def test_a_hand_that_just_came_into_view_does_not_scroll():
    assert play(ScrollFlick(), [None] * 10 + [hand()] + stroke(0, 0.5) + [hand(tip_y=0.5)] * 20) == []


def test_nothing_scrolls_while_busy_or_right_after():
    f, t = ScrollFlick(), 0.0
    for h in STILL + stroke(0, 0.5):
        assert f.process(h, t, busy=True) is None
        t += FRAME
    assert play(f, stroke(0.5, 0) + STILL, t) == []


# From here on with a jointed hand, whose landmarks go through the real measurement.

HOLDS = [(0, 0, 0), (40, 0, 0), (70, 0, 0), (20, 0, 50), (20, 0, -50), (10, 30, 0)]


def bend(a, b, n=5, **kw):
    return [jointed_hand(a + (b - a) * (i + 1) / n, **kw) for i in range(n)]


@pytest.mark.parametrize("turn", HOLDS)
def test_bending_the_finger_scrolls_down_and_stretching_it_up_however_the_hand_is_held(turn):
    rest, bent = [jointed_hand(10, turn=turn)] * 10, [jointed_hand(55, turn=turn)] * 10
    down = rest + bend(10, 55, turn=turn) + bend(55, 10, turn=turn) + rest
    assert [e.down for _, e in play(ScrollFlick(), down)] == [True]
    up = bent + bend(55, 10, turn=turn) + bend(10, 55, turn=turn) + bent
    assert [e.down for _, e in play(ScrollFlick(), up)] == [False]


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("way", [-1, 1])
def test_turning_and_carrying_the_whole_hand_does_not_scroll(axis, way):
    """60 degrees in a fifth of a second, across a third of the picture, and back."""
    def at(i):
        turn = [20, 0, 0]
        turn[axis] += 10 * i * way
        return jointed_hand(turn=turn, x=0.5 + 0.05 * i * way, y=0.6 + 0.05 * i)
    there = [at(i) for i in range(7)]
    assert play(ScrollFlick(), [at(0)] * 10 + there + [at(6)] * 10 + there[::-1] + [at(0)] * 10) == []


def test_a_trembling_hand_does_not_scroll_but_its_flick_does():
    """Landmarks off by 2% of the palm in every picture, for 20 seconds."""
    rng = np.random.default_rng(3)
    shaky = dict(noise=0.02, rng=rng)
    f = ScrollFlick()
    assert play(f, [jointed_hand(**shaky) for _ in range(600)]) == []
    frames = bend(15, 60, **shaky) + bend(60, 15, **shaky) + [jointed_hand(**shaky) for _ in range(20)]
    assert [e.down for _, e in play(f, frames, 600 * FRAME)] == [True]


def test_pinching_with_a_jointed_hand_does_not_scroll():
    close = [jointed_hand(15 + 6 * i, thumb=i / 5) for i in range(6)]
    frames = [close[0]] * 10 + close + [close[-1]] * 4 + close[::-1] + [close[0]] * 10
    assert min(h.pinch for h in frames) < 0.1 and play(ScrollFlick(), frames) == []
