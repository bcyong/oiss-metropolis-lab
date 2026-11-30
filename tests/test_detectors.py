"""The PeopleNet decoders, NMS, preprocessing and Detector, on hand-built tensors."""

import numpy as np
import pytest

from lab.detectors.boxes import Detection, nms, nms_per_class
from lab.detectors.peoplenet import GridDecoder
from lab.detectors.models import SPECS, Detector
from lab.detectors.preprocess import IMAGENET_MEAN, IMAGENET_STD, Preprocess, left_half, to_tensor
from lab.detectors.transformer import QueryDecoder


def encode_grid(boxes, labels=("person", "bag", "face"), size=(960, 544), stride=16, norm=35.0, score=0.9):
    """Write boxes into DetectNet_v2 output tensors the way the network is trained to."""
    gw, gh = size[0] // stride, size[1] // stride
    cov = np.zeros((1, len(labels), gh, gw), np.float32)
    bbox = np.zeros((1, 4 * len(labels), gh, gw), np.float32)
    for label, (x1, y1, x2, y2) in boxes:
        c = labels.index(label)
        for row in range(gh):
            for col in range(gw):
                cx, cy = col * stride + 0.5, row * stride + 0.5
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    cov[0, c, row, col] = score
                    bbox[0, 4 * c : 4 * c + 4, row, col] = [(cx - x1) / norm, (cy - y1) / norm, (x2 - cx) / norm, (y2 - cy) / norm]
    return cov, bbox


def test_grid_decoder_recovers_boxes_and_scales_to_the_source_image():
    cov, bbox = encode_grid([("person", (100, 50, 220, 400)), ("face", (140, 60, 180, 100))])
    found = GridDecoder().decode(cov, bbox, image_size=(896, 672))
    people = [d for d in found if d.label == "person"]
    faces = [d for d in found if d.label == "face"]
    assert len(people) == 1 and len(faces) == 1
    sx, sy = 896 / 960, 672 / 544
    p = people[0]
    assert (p.x1, p.y1, p.x2, p.y2) == pytest.approx((100 * sx, 50 * sy, 220 * sx, 400 * sy), abs=1e-3)
    assert p.score == pytest.approx(0.9)


def test_grid_decoder_accepts_nhwc_and_drops_low_coverage():
    cov, bbox = encode_grid([("person", (300, 100, 400, 300))], score=0.3)
    assert GridDecoder().decode(cov.transpose(0, 2, 3, 1), bbox.transpose(0, 2, 3, 1), (960, 544)) == []
    cov, bbox = encode_grid([("person", (300, 100, 400, 300))], score=0.8)
    assert len(GridDecoder().decode(cov.transpose(0, 2, 3, 1), bbox.transpose(0, 2, 3, 1), (960, 544))) == 1


def test_nms_keeps_the_best_of_overlapping_boxes_per_class():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert nms(boxes, np.array([0.5, 0.9, 0.7]), 0.5) == [1, 2]
    dets = [Detection("person", 0.9, 0, 0, 10, 10), Detection("face", 0.8, 1, 1, 9, 9)]
    assert len(nms_per_class(dets, 0.5)) == 2  # a face never suppresses its person


def test_query_decoder_takes_sigmoid_top_scores_in_pixels():
    logits = np.full((1, 900, 3), -8.0, np.float32)
    boxes = np.zeros((1, 900, 4), np.float32)
    logits[0, 7, 0] = 3.0  # person
    boxes[0, 7] = [0.5, 0.5, 0.2, 0.4]
    logits[0, 9, 2] = 0.0  # face at 0.5, below its threshold
    found = QueryDecoder(labels=("person", "bag", "face")).decode(logits, boxes, (896, 672))
    assert len(found) == 1
    d = found[0]
    assert d.label == "person" and d.score == pytest.approx(1 / (1 + np.exp(-3)))
    assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx((358.4, 201.6, 537.6, 470.4), abs=1e-3)


def test_query_decoder_rejects_a_label_count_that_does_not_match():
    with pytest.raises(ValueError, match="classes"):
        QueryDecoder(labels=("person",)).decode(np.zeros((1, 4, 3)), np.zeros((1, 4, 4)), (10, 10))


def test_preprocess_makes_rgb_nchw_in_the_model_size():
    frame = np.zeros((672, 1792, 3), np.uint8)
    frame[:, :896] = (255, 0, 0)  # left half blue in BGR
    t = to_tensor(left_half(frame), Preprocess())
    assert t.shape == (1, 3, 544, 960) and t.dtype == np.float32
    assert t[0, 2].mean() == pytest.approx(1.0) and t[0, 0].mean() == 0.0  # blue lands in channel 2
    norm = to_tensor(left_half(frame), Preprocess(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    assert norm[0, 0].mean() == pytest.approx(-IMAGENET_MEAN[0] / IMAGENET_STD[0], abs=1e-5)


class FakeSession:
    """Answers like a PeopleNet ONNX session: one confident person in the middle."""

    class _T:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    def get_inputs(self):
        return [self._T("input_1:0", [1, 3, 544, 960])]

    def get_outputs(self):
        return [self._T("output_bbox/BiasAdd:0", [1, 12, 34, 60]), self._T("output_cov/Sigmoid:0", [1, 3, 34, 60])]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, names, feeds):
        (x,) = feeds.values()
        assert x.shape == (1, 3, 544, 960) and x.dtype == np.float32
        cov = np.zeros((1, 3, 34, 60), np.float32)
        bbox = np.zeros((1, 12, 34, 60), np.float32)
        cov[0, 0, 17, 30] = 0.9
        bbox[0, 0:4, 17, 30] = [1.0, 1.5, 1.0, 1.5]
        return [bbox, cov] if names[0].startswith("output_bbox") else [cov, bbox]


def test_detector_finds_tensors_by_name_and_scales_boxes_to_the_frame():
    det = Detector(SPECS["peoplenet"], session=FakeSession(), labels=("person", "bag", "face"))
    boxes, ms = det.infer(np.zeros((672, 896, 3), np.uint8))
    (b,) = boxes
    assert b.label == "person" and b.score == pytest.approx(0.9) and ms >= 0
    cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
    assert cx == pytest.approx(30 * 16 * 896 / 960, rel=0.05) and cy == pytest.approx(17 * 16 * 672 / 544, rel=0.05)


def test_detector_threshold_replaces_the_person_cut_off():
    loose = Detector(SPECS["peoplenet"], session=FakeSession(), labels=("person", "bag", "face"), threshold=0.05)
    strict = Detector(SPECS["peoplenet"], session=FakeSession(), labels=("person", "bag", "face"), threshold=0.99)
    image = np.zeros((672, 896, 3), np.uint8)
    n_loose = sum(d.label == "person" for d in loose.infer(image)[0])
    n_strict = sum(d.label == "person" for d in strict.infer(image)[0])
    assert n_loose >= 1 and n_strict == 0


def test_query_decoder_takes_an_extra_first_class_as_taos_unused_background():
    logits = np.full((1, 2, 4), -9.0, np.float32)
    logits[0, 0, 1] = 3.0  # class 1, the first label
    logits[0, 1, 0] = 3.0  # class 0, unused in TAO, so never a box
    boxes = np.array([[[0.5, 0.5, 0.2, 0.4], [0.5, 0.5, 0.2, 0.4]]], np.float32)
    found = QueryDecoder(labels=("person", "bag", "face")).decode(logits, boxes, (100, 100))
    assert [d.label for d in found] == ["person"]
