"""The real models on MediaPipe's public sample photos. Get them with scripts/fetch-test-photos.sh."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from lookpoint.core.hand import Pose
from lookpoint.tracking import ASSETS, FaceTracker, HandTracker

PHOTOS = Path(__file__).parent / "photos"
pytestmark = pytest.mark.skipif(
    not (PHOTOS / "portrait.jpg").exists() or not (ASSETS / "face_landmarker.task").exists(),
    reason="run scripts/fetch-models.sh and scripts/fetch-test-photos.sh")


def photo(name):
    rgb = cv2.cvtColor(cv2.imread(str(PHOTOS / name)), cv2.COLOR_BGR2RGB)
    k = 640 / max(rgb.shape)
    return np.ascontiguousarray(cv2.resize(rgb, None, fx=k, fy=k))


def use(create, *frames):
    t = create()
    try:
        return [t.detect(f, 1 + 33 * i) for i, f in enumerate(frames)]
    finally:
        t.close()


def test_face_gives_usable_numbers_and_the_eye_model_agrees_with_the_phone_app():
    r, = use(FaceTracker, photo("portrait.jpg"))
    assert r.features.shape == (13,)
    assert -0.3 < r.features[1] < 0.3 and r.closed < 0.4 and r.steady
    assert 20 < -r.features[10] < 200  # cm from the camera
    assert r.features[11:] == pytest.approx([-0.131, -0.396], abs=0.06)  # its reference for this photo
    for iris, a, b in ((468, 33, 133), (473, 263, 362)):  # each iris centre lies between its eye corners
        x = sorted(r.landmarks[[a, b], 0])
        assert x[0] < r.landmarks[iris, 0] < x[1]


def test_mirrored_face_looks_the_other_way():
    img = photo("portrait.jpg")
    a, = use(FaceTracker, img)
    b, = use(FaceTracker, np.ascontiguousarray(img[:, ::-1]))
    for i in (0, 5, 11):  # iris across, yaw, eye model across
        assert a.features[i] == pytest.approx(-b.features[i], abs=0.08)


def test_open_hand_is_not_a_pinch_and_thumbs_up_is_a_fist():
    victory, = use(HandTracker, photo("victory.jpg"))
    assert victory.pinch > 0.5 and victory.pose is Pose.OTHER
    thumb, = use(HandTracker, photo("thumb_up.jpg"))
    assert thumb.pose is Pose.FIST


def test_blank_picture_has_no_face_or_hand():
    blank = np.zeros((480, 640, 3), np.uint8)
    assert use(FaceTracker, blank) == [None] and use(HandTracker, blank) == [None]
