"""The PeopleNet decoders, NMS and preprocessing, on hand-built tensors."""

import numpy as np
import pytest

from people_detection.boxes import Detection, nms, nms_per_class
from people_detection.peoplenet import GridDecoder
from people_detection.preprocess import IMAGENET_MEAN, IMAGENET_STD, Preprocess, left_half, to_tensor
from people_detection.transformer import QueryDecoder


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
