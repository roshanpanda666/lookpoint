import pytest

from lookpoint.control import Controller
from lookpoint.core.hand import Pose
from lookpoint.core.snap import Box
from sim import DEG, FRAME, H, PX_PER_CM, W, hand


class Mouse:
    def __init__(self):
        self.at, self.clicks, self.moves, self.wheel = (5, 5), [], 0, []

    def position(self):
        return self.at

    def move(self, x, y):
        self.at, self.moves = (x, y), self.moves + 1

    def click(self, x, y):
        self.at = (x, y)
        self.clicks.append((x, y))

    def scroll(self, clicks, down):
        self.wheel.append((clicks, down))


class Exact:
    """Stands in for the gaze model: the features are the position."""
    def predict(self, features):
        return features


class Desk:
    def __init__(self, boxes=(), model=Exact(), **settings):
        self.mouse, self.t = Mouse(), 0.0
        self.c = Controller(model, W, H, PX_PER_CM, DEG, self.mouse, lambda: list(boxes), 1.0, **settings)

    def play(self, n, look, h=None, face=True, steady=True):
        for _ in range(n):
            if self.c.gaze:
                self.c.on_face(self.t, look if face else None, steady)
            self.c.on_hand(self.t, h)
            self.t += FRAME

    def flick(self, frames=4, travel=0.4, **kw):
        """Moves the index fingertip, one frame at a time, as a flick does."""
        for i in range(frames):
            self.play(1, A, hand(tip_y=travel * (i + 1) / frames, **kw))
        self.play(1, A, hand(tip_y=travel, **kw))  # the stroke ends


A, B = (400, 300), (1500, 800)
OPEN, PINCHED = hand(0.8), hand(0.15)


def test_cursor_follows_the_eyes():
    d = Desk()
    d.play(10, A)
    assert d.mouse.at == A
    d.play(10, B)
    assert d.mouse.at == B and d.mouse.clicks == [] and d.c.state == "on"


def test_pinch_clicks_where_the_eyes_were_when_it_began():
    d = Desk()
    d.play(20, A, OPEN)
    d.play(1, A, PINCHED)
    d.play(10, B, PINCHED)  # the eyes move on while the fingers are still closed
    assert d.c.state == "pinch" and d.mouse.at == A
    d.play(10, B, OPEN)
    assert d.mouse.clicks == [A]
    assert d.mouse.at == B  # and the cursor follows again


def test_pinch_just_after_the_eyes_left_still_hits():
    d = Desk()
    d.play(20, A, OPEN)
    d.play(2, B, OPEN)
    d.play(6, B, PINCHED)
    d.play(6, B, OPEN)
    assert d.mouse.clicks == [A]


def test_snap_moves_the_cursor_to_the_button_and_clicks_it():
    d = Desk([Box(420, 310, 480, 340)])
    d.play(20, A, OPEN)
    assert d.mouse.at == (450, 325)
    d.play(5, A, PINCHED)
    d.play(5, A, OPEN)
    assert d.mouse.clicks == [(450, 325)]


def test_nudge_moves_the_click():
    d = Desk()
    d.play(20, A, OPEN)
    d.play(8, A, PINCHED)
    for i in range(60):
        d.play(1, B, hand(0.15, x=0.5 + 0.005 * min(i, 30)))
    d.play(5, B, hand(0.8, x=0.65))
    (x, y), = d.mouse.clicks
    assert 450 < x < 600 and abs(y - A[1]) <= 2


@pytest.mark.parametrize("h", [None, hand(0.1, Pose.FIST)])
def test_losing_the_hand_does_not_click(h):
    d = Desk()
    d.play(20, A, OPEN)
    d.play(5, A, PINCHED)
    d.play(12, A, h)
    d.play(12, A, OPEN)
    assert d.mouse.clicks == [] and d.c.state == "on"


def test_fist_pauses_everything_until_an_open_palm():
    d = Desk()
    d.play(20, A, OPEN)
    d.play(20, A, hand(0.1, Pose.FIST))
    assert d.c.state == "paused"
    d.play(20, B, OPEN)
    d.play(6, B, PINCHED)
    d.play(6, B, OPEN)
    assert d.mouse.at == A and d.mouse.clicks == []
    d.play(12, B, hand(0.9, Pose.OPEN))
    d.play(5, B)
    assert d.c.state == "on" and d.mouse.at == B


def test_the_real_mouse_wins():
    d = Desk()
    d.play(20, A, OPEN)
    d.mouse.at = (1000, 1000)
    d.play(20, B, OPEN)
    assert d.mouse.at == (1000, 1000) and d.c.state == "mouse"
    d.play(6, B, PINCHED)
    d.play(6, B, OPEN)
    assert d.mouse.clicks == []
    d.play(40, B, OPEN)
    assert d.mouse.at == B


@pytest.mark.parametrize("how, state", [(dict(face=False), "no face"), (dict(steady=False), "on")])
def test_no_face_or_a_blink_leaves_the_cursor_alone(how, state):
    d = Desk()
    d.play(10, A)
    d.play(20, B, **how)
    assert d.mouse.at == A and d.c.state == state


def test_looking_at_another_monitor_neither_moves_nor_clicks():
    d = Desk()
    d.play(10, A)
    d.play(30, (-900, 500), OPEN)
    assert d.mouse.at == A and d.c.state == "away"
    d.play(6, (-900, 500), PINCHED)
    d.play(6, (-900, 500), OPEN)
    assert d.mouse.clicks == []


def test_gaze_slightly_outside_stays_at_the_edge():
    d = Desk()
    d.play(10, (W + 100, -50))
    assert d.mouse.at == (W - 1, 0)


def test_an_index_flick_scrolls():
    d = Desk()
    d.play(10, A, OPEN)
    d.flick()
    assert d.mouse.wheel == [(3, True)] and d.mouse.clicks == []


def test_the_scroll_speed_sets_the_steps():
    d = Desk(scroll_clicks=6)
    d.play(10, A, OPEN)
    d.flick(travel=-0.4)
    assert d.mouse.wheel == [(6, False)]


def test_scrolling_can_be_turned_off():
    d = Desk(scroll=False)
    d.play(10, A, OPEN)
    d.flick()
    assert d.mouse.wheel == []


def test_no_scrolling_while_paused():
    d = Desk()
    d.play(20, A, hand(0.1, Pose.FIST))
    assert d.c.state == "paused"
    d.flick()
    assert d.mouse.wheel == []


def test_no_scrolling_while_the_fingers_are_pinched():
    d = Desk()
    d.play(20, A, OPEN)
    d.play(5, A, PINCHED)
    d.flick(pinch=0.15)
    d.play(5, A, OPEN)
    assert d.mouse.wheel == [] and d.mouse.clicks == [A]


def test_no_scrolling_while_the_real_mouse_is_in_use():
    d = Desk()
    d.play(10, A, OPEN)
    d.mouse.at = (1000, 1000)
    d.play(2, A, OPEN)
    d.flick()
    assert d.mouse.wheel == [] and d.c.state == "mouse"


def test_a_click_does_not_scroll():
    """On their way to the thumb and back, the index finger goes as far as in a flick."""
    d = Desk()
    d.play(20, A, OPEN)
    way = [hand(0.8 - 0.13 * i, tip_y=0.09 * i) for i in range(6)]
    for h in way + [way[-1]] * 4 + way[::-1]:
        d.play(1, A, h)
    d.play(20, A, OPEN)
    assert d.mouse.clicks == [A] and d.mouse.wheel == []


def test_hand_only_clicks_where_the_cursor_is_without_any_eyes():
    d = Desk(model=None)
    d.mouse.at = (800, 600)
    d.play(20, A, OPEN)
    assert d.c.state == "hand" and d.mouse.moves == 0
    d.play(5, A, PINCHED)
    assert d.c.state == "pinch"
    d.play(5, A, OPEN)
    assert d.mouse.clicks == [(800, 600)]
    d.play(12, A, None)
    assert d.c.state == "no hand"


def carry(d, fro, to, n=20, **kw):
    for i in range(n):
        d.play(1, A, hand(x=fro + (to - fro) * (i + 1) / n, **kw))
    d.play(10, A, hand(x=to, **kw))


def test_hand_only_carries_the_cursor_without_clicking():
    d = Desk(model=None)
    d.mouse.at = (400, 500)
    d.play(10, A, hand(x=0.3))
    carry(d, 0.3, 0.5)
    assert d.mouse.at[0] == pytest.approx(400 + 0.2 * 60 * PX_PER_CM, abs=20) and d.mouse.at[1] == 500
    assert d.mouse.clicks == []
    at = d.mouse.at
    for i in range(12):  # a short fist lifts the mouse
        d.play(1, A, hand(x=0.5 - 0.2 * i / 11, pose=Pose.FIST))
    assert d.mouse.at == at and d.c.state != "paused"
    carry(d, 0.3, 0.9)
    assert d.mouse.at == (W - 1, 500)  # and the edge stops it


def test_hand_only_is_faster_with_more_sensitivity():
    ends = []
    for s in (0.5, 1.0):
        d = Desk(model=None, sensitivity=s)
        d.play(10, A, hand(x=0.3))
        carry(d, 0.3, 0.5)
        ends.append(d.mouse.at[0] - 5)
    assert ends[1] == pytest.approx(2 * ends[0], abs=3)


def test_hand_only_snaps_to_a_button():
    d = Desk([Box(700, 480, 760, 510)], model=None)
    d.mouse.at = (400, 500)
    d.play(10, A, hand(x=0.3))
    carry(d, 0.3, 0.3 + 325 / (60 * PX_PER_CM))
    assert d.mouse.at == (730, 495)


def test_hand_only_does_not_click_on_another_monitor():
    d = Desk(model=None)
    d.mouse.at = (-300, 400)
    d.play(20, A, OPEN)
    assert d.c.state == "elsewhere"
    d.play(5, A, PINCHED)
    d.play(5, A, OPEN)
    assert d.mouse.clicks == [] and d.mouse.at == (-300, 400)


def test_hand_only_pauses_with_a_fist_and_lets_the_real_mouse_win():
    d = Desk(model=None)
    d.play(10, A, hand(x=0.3))
    d.play(20, A, hand(x=0.3, pose=Pose.FIST))
    assert d.c.state == "paused"
    carry(d, 0.3, 0.6)
    assert d.mouse.moves == 0
    d.play(12, A, hand(x=0.6, pose=Pose.OPEN))
    d.mouse.at = (1000, 1000)
    carry(d, 0.6, 0.4)
    assert d.mouse.at == (1000, 1000) and d.c.state == "mouse"


def test_hand_only_scrolls_too():
    d = Desk(model=None)
    d.play(10, A, OPEN)
    d.flick()
    assert d.mouse.wheel == [(3, True)]
