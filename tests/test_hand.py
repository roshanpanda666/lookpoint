import numpy as np
import pytest

from lookpoint.core.hand import (Cancel, Down, FistPause, HandFrame, HandMouse, Move, PinchAim, PinchDetector, Pose, Up, pose_of)
from sim import FRAME, hand, jointed_hand


def play(aim, frames, t=0.0):
    """Feeds hands at camera speed; returns [(time, event)]."""
    out = []
    for h in frames:
        e = aim.process(h, t)
        if e:
            out.append((t, e))
        t += FRAME
    return out


OPEN, CLOSED = [hand(0.8)] * 12, [hand(0.15)] * 6


def test_quick_pinch_gives_down_with_the_first_touch_then_up():
    (_, down), (_, up) = play(PinchAim(1000), OPEN + CLOSED + OPEN)
    assert isinstance(down, Down) and down.onset == pytest.approx(12 * FRAME)
    assert isinstance(up, Up) and not up.nudged


def test_one_closed_frame_is_not_a_pinch():
    assert play(PinchAim(1000), OPEN + [hand(0.25)] + OPEN) == []


def test_hand_that_comes_into_view_pinched_does_nothing():
    assert play(PinchAim(1000), [None] * 3 + CLOSED * 2 + OPEN) == []


def test_a_new_hand_cannot_pinch_at_once():
    assert play(PinchAim(1000), [hand(0.8)] * 4 + CLOSED + OPEN) == []


def test_far_hands_are_ignored():
    assert play(PinchAim(1000), [hand(h.pinch, size=0.05) for h in OPEN + CLOSED + OPEN]) == []


def test_moving_the_pinched_hand_nudges_and_jitter_does_not():
    still = [hand(0.15, x=0.5 + 0.004 * (-1) ** i) for i in range(20)]
    assert [type(e) for _, e in play(PinchAim(1000), OPEN + still + OPEN)] == [Down, Up]
    moving = [hand(0.15, x=0.5 + 0.01 * min(i, 20)) for i in range(50)]
    events = [e for _, e in play(PinchAim(1000), OPEN + moving + [hand(0.8, x=0.7)] * 3)]
    moves = [e for e in events if isinstance(e, Move)]
    assert moves[0].dx < 20  # starts without a jump
    assert 60 < moves[-1].dx < 200 and abs(moves[-1].dy) < 1
    assert events[-1] == Up(nudged=True)


@pytest.mark.parametrize("end", [None, hand(0.2, Pose.FIST)])
def test_losing_the_hand_or_making_a_fist_cancels(end):
    events = play(PinchAim(1000), OPEN + CLOSED + [end] * 12)
    assert [type(e) for _, e in events] == [Down, Cancel]


def test_short_dropout_keeps_the_pinch():
    events = play(PinchAim(1000), OPEN + CLOSED + [None] * 4 + CLOSED + OPEN)
    assert [type(e) for _, e in events] == [Down, Up]


def test_detector_needs_the_fingers_to_part_before_the_next_pinch():
    d, fired = PinchDetector(), []
    for i, r in enumerate([0.8] * 5 + [0.1] * 60 + [0.8] * 5 + [0.1] * 5):
        if d.process(r, i * FRAME) is not None:
            fired.append(i)
    assert len(fired) == 2


def test_fist_pauses_and_palm_resumes():
    p = FistPause()

    def hold(pose, ms, t0):
        for t in np.arange(t0, t0 + ms, FRAME):
            p.process(hand(pose=pose), t)
    hold(Pose.FIST, 300, 0)
    assert not p.paused
    hold(Pose.OTHER, 100, 300)
    hold(Pose.FIST, 600, 400)
    assert p.paused
    hold(Pose.OTHER, 1000, 1000)
    assert p.paused
    hold(Pose.OPEN, 400, 2000)
    assert not p.paused


def shape(tip, joint):
    """A hand whose fingertips and middle joints have these distances from the wrist."""
    p = np.zeros((21, 3))
    for i, (t, j) in enumerate([(8, 6), (12, 10), (16, 14), (20, 18)]):
        p[t], p[j] = (0.01 * i, -tip, 0), (0.01 * i, -joint, 0)
    p[9], p[5], p[17] = (0, -0.08, 0), (0.03, -0.08, 0), (-0.03, -0.08, 0)
    return p


def test_poses():
    assert pose_of(shape(0.05, 0.08)) is Pose.FIST
    assert pose_of(shape(0.17, 0.11)) is Pose.OPEN
    assert pose_of(shape(0.12, 0.10)) is Pose.OTHER


def landmarks():
    """Wrist low, hand upright, index tip above it and the thumb beside it."""
    image = np.full((21, 3), 0.5)
    image[:, 2] = 0
    image[0] = (0.3, 0.8, 0)
    image[9] = (0.3, 0.6, 0)
    image[4], image[8] = (0.30, 0.5, 0), (0.33, 0.5, 0)
    return image


def test_hand_frame_is_mirrored_and_measures_true_distances():
    f = HandFrame.of(shape(0.12, 0.10), landmarks(), 16 / 9)
    assert f.x == pytest.approx(0.7)
    assert f.pinch == pytest.approx(0.03 * 16 / 9 / 0.2)


def test_the_fingers_are_measured_on_the_hand_and_not_in_the_picture():
    """What the scroll gesture needs: only bending a finger changes its numbers."""
    f = jointed_hand()
    for other in (jointed_hand(x=0.2, y=0.4), jointed_hand(turn=(50, 20, -40)), jointed_hand(thumb=1)):
        assert other.index == pytest.approx(f.index) and other.others == pytest.approx(f.others)
    assert np.linalg.norm(np.subtract(jointed_hand(index=50).index, f.index)) > 0.4
    assert jointed_hand(index=50).others == pytest.approx(f.others)


def test_a_palm_that_cannot_be_measured_gives_no_finger():
    assert HandFrame.of(np.zeros((21, 3)), landmarks(), 16 / 9).turn is None


def test_carrying_the_hand_moves_the_mouse_and_lifting_it_does_not():
    m = HandMouse(1000)
    go = lambda xs, t: np.sum([m.process(hand(x=x), t + i * FRAME) for i, x in enumerate(xs)], axis=0)
    dx, dy = go([0.3] * 5 + [0.3 + 0.01 * i for i in range(21)] + [0.5] * 20, 0)
    assert dx == pytest.approx(200, abs=5) and dy == 0
    m.lift()
    assert go([0.2] * 10, 2000) == pytest.approx([0, 0])
    rng = np.random.default_rng(1)
    assert np.abs(go(0.2 + rng.normal(0, 0.001, 300), 3000)).max() < 3  # trembling
