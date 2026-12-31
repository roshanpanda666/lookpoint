import pytest

from lookpoint.control import Controller
from lookpoint.core.hand import Pose
from lookpoint.core.snap import Box
from sim import DEG, FRAME, H, PX_PER_CM, W, hand


class Mouse:
    def __init__(self):
        self.at, self.clicks, self.moves = (5, 5), [], 0

    def position(self):
        return self.at

    def move(self, x, y):
        self.at, self.moves = (x, y), self.moves + 1

    def click(self, x, y):
        self.at = (x, y)
        self.clicks.append((x, y))


class Exact:
    """Stands in for the gaze model: the features are the position."""
    def predict(self, features):
        return features


class Desk:
    def __init__(self, boxes=()):
        self.mouse, self.t = Mouse(), 0.0
        self.c = Controller(Exact(), W, H, PX_PER_CM, DEG, self.mouse, lambda: list(boxes), 1.0)

    def play(self, n, look, h=None, face=True, steady=True):
        for _ in range(n):
            self.c.on_face(self.t, look if face else None, steady)
            self.c.on_hand(self.t, h)
            self.t += FRAME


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
