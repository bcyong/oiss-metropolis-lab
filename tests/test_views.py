"""Letterboxed and turned views, and replaying a pass at stricter thresholds."""

import numpy as np
import pytest

from lab.detectors import Detection, Replay, ViewDetector, letterbox, turn, unturn, with_views
from lab.detectors.views import parse_rotations
from lab.perceive.synthetic import BlobDetector

W, H = 896, 672


def test_letterbox_pads_bottom_or_right_to_the_model_shape():
    wide = letterbox(np.ones((672, 896, 3), np.uint8), 960, 544)
    assert wide.shape == (672, 1186, 3) and wide[:, 896:].max() == 0 and wide[:, :896].min() == 1
    tall = letterbox(np.ones((100, 960, 3), np.uint8), 960, 544)
    assert tall.shape == (544, 960, 3)


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_a_box_found_on_a_turned_frame_maps_back_to_the_same_pixels(degrees):
    frame = np.zeros((H, W, 3), np.uint8)
    frame[100:300, 600:700] = 255  # a 100 x 200 person
    turned = turn(frame, degrees)
    ys, xs = np.nonzero(turned[:, :, 0])
    found = Detection("person", 0.9, xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    back = unturn(found, degrees, (W, H))
    assert (back.x1, back.y1, back.x2, back.y2) == pytest.approx((600, 100, 700, 300), abs=1)


def test_view_detector_finds_the_same_person_in_every_turn_and_merges_them():
    frame = np.zeros((H, W, 3), np.uint8)
    frame[100:300, 600:700] = 255
    one = ViewDetector(BlobDetector())
    four = ViewDetector(BlobDetector(), rotations=(0, 90, 180, 270), letterbox=True)
    (a,), _ = one.infer(frame)
    (b,), ms = four.infer(frame)
    assert (b.x1, b.y1, b.x2, b.y2) == pytest.approx((a.x1, a.y1, a.x2, a.y2), abs=1)
    assert ms == pytest.approx(4.0)  # one pass per turn


def test_boxes_in_the_letterbox_padding_are_dropped():
    class PadFinder:
        spec, providers = BlobDetector.spec, ["CPUExecutionProvider"]

        def infer(self, image):
            h, w = image.shape[:2]
            return [Detection("person", 0.9, w - 50, h - 50, w - 10, h - 10)], 1.0

    assert ViewDetector(PadFinder(), letterbox=True).infer(np.zeros((H, W, 3), np.uint8))[0] == []


def test_with_views_leaves_a_plain_detector_alone_and_checks_turns():
    det = BlobDetector()
    assert with_views(det) is det
    assert isinstance(with_views(det, letterbox=True), ViewDetector)
    with pytest.raises(ValueError):
        with_views(det, rotations=(45,))
    assert parse_rotations("0,90, 180,270") == (0, 90, 180, 270)


def test_replay_keeps_boxes_at_or_above_a_stricter_threshold_without_rerunning():
    class Scored:
        spec, providers, calls = BlobDetector.spec, [], 0

        def infer(self, image):
            self.calls += 1
            return [Detection("person", s, 0, 0, 10, 10) for s in (0.15, 0.3, 0.6)] + [Detection("bag", 0.1, 0, 0, 5, 5)], 2.0

    inner = Scored()
    r = Replay(inner)
    img = np.zeros((4, 4, 3), np.uint8)
    assert len(r.infer(img)[0]) == 4
    r.at(0.3)
    dets, ms = r.infer(img)
    assert sorted(d.score for d in dets if d.label == "person") == [0.3, 0.6] and ms == 2.0
    assert any(d.label == "bag" for d in dets) and inner.calls == 1
