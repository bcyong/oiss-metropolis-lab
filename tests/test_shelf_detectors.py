"""Exercise 4: the hosted NVIDIA detectors' client and answer parsing, against a fake API."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

from lab.shelf import gaps, scale
from lab.shelf.boxes import EMPTY, PRODUCT, Box, match, nms
from lab.shelf.dataset import ShelfPhoto, load_sku110k
from lab.shelf.detectors import GroundingDino, Labels, RetailObjectDetection, parse_detections, zip_json
from lab.shelf.nvcf import ASSETS, STATUS, Cache, Client, Response

import shelf_fixture as F


def _zip(doc) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("result/output.json", json.dumps(doc))
    return buf.getvalue()


ANSWER = {"frames": [{"frame": 0, "bboxes": [
    {"label": "product", "score": 0.8, "bbox": [10, 20, 50, 120]},
    {"label": "empty shelf", "score": 0.6, "bbox": [60, 20, 140, 120]},
]}]}


class FakeApi:
    def __init__(self, refuse_images: bool = False, pending: int = 1) -> None:
        self.calls = []
        self.refuse_images = refuse_images
        self.pending = pending
        self.bodies = []

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url))
        if url == ASSETS:
            ctype = json.loads(body)["contentType"]
            return Response(200, {}, json.dumps({"uploadUrl": f"https://s3.example/{len(self.calls)}", "assetId": f"asset-{ctype}"}).encode())
        if url.startswith("https://s3.example/"):
            return Response(200, {}, b"")
        if url.startswith(STATUS):
            return Response(200, {}, _zip(ANSWER))
        self.bodies.append(json.loads(body))
        assert headers["NVCF-INPUT-ASSET-REFERENCES"] == headers["NVCF-FUNCTION-ASSET-IDS"]
        if self.refuse_images and "image/jpeg" in headers["NVCF-INPUT-ASSET-REFERENCES"]:
            return Response(422, {}, b'{"detail":"video only"}')
        if self.pending:
            self.pending -= 1
            return Response(202, {"NVCF-REQID": "req-1"}, b"")
        return Response(200, {}, _zip(ANSWER))


PHOTO = ShelfPhoto("p", None, 200, 150)  # type: ignore[arg-type]
IMAGE = np.zeros((150, 200, 3), np.uint8)


def test_grounding_dino_uploads_invokes_and_polls(tmp_path):
    api = FakeApi()
    det = GroundingDino(client=Client("key", api, poll_seconds=0), cache=Cache(tmp_path))
    boxes = det.detect(IMAGE, PHOTO)
    assert sorted(b.label for b in boxes) == [EMPTY, PRODUCT]
    body = api.bodies[0]
    assert body["model"] == "Grounding-Dino" and body["threshold"] == 0.3
    content = body["messages"][0]["content"]
    assert content[0]["text"] == "product . empty shelf"
    assert content[1]["media_url"]["url"] == "data:image/jpeg;asset_id,asset-image/jpeg"
    assert ("GET", STATUS + "req-1") in api.calls
    # A second look at the same image comes from the cache, with no calls.
    n = len(api.calls)
    assert det.detect(IMAGE, PHOTO) == boxes and len(api.calls) == n


def test_grounding_dino_falls_back_to_a_still_clip(tmp_path):
    api = FakeApi(refuse_images=True, pending=0)
    boxes = GroundingDino(client=Client("key", api), cache=Cache(None)).detect(IMAGE, PHOTO)
    assert len(boxes) == 2
    assert api.bodies[-1]["messages"][0]["content"][1]["media_url"]["url"].startswith("data:video/mp4;asset_id,")


def test_retail_object_detection_sends_a_clip_and_reads_one_class():
    api = FakeApi(pending=0)
    boxes = RetailObjectDetection(client=Client("key", api)).detect(IMAGE, PHOTO)
    assert api.bodies[0] == {"input_video": "asset-video/mp4", "threshold": 0.5}
    assert {b.label for b in boxes} == {PRODUCT}


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        Client()


@pytest.mark.parametrize(
    "doc,fmt",
    [
        ({"detections": [{"class": "product", "confidence": 0.9, "bbox": [10, 20, 50, 120]}]}, "auto"),
        ({"bboxes": [[10, 20, 40, 100]], "labels": ["product"], "scores": [0.9]}, "xywh"),
        ([{"label": "product", "box": {"xmin": 10, "ymin": 20, "xmax": 50, "ymax": 120}}], "auto"),
        ({"objects": [{"phrase": "product", "x": 10, "y": 20, "w": 40, "h": 100}]}, "auto"),
        ({"bboxes": [{"bbox": [0.05, 20 / 150, 0.25, 0.8], "label": "product"}]}, "auto"),
        ({"bboxes": [{"bbox": [30, 70, 40, 100], "label": "product"}]}, "cxcywh"),
    ],
)
def test_parse_detections_reads_common_layouts(doc, fmt):
    boxes = parse_detections(doc, 200, 150, fmt)
    assert len(boxes) == 1
    b = boxes[0]
    assert (round(b.x1), round(b.y1), round(b.x2), round(b.y2)) == (10, 20, 50, 120)


def test_zip_json_takes_plain_json_too():
    assert zip_json(b'{"a": 1}') == [{"a": 1}]
    assert zip_json(_zip(ANSWER)) == [ANSWER]


def test_matching_and_nms():
    a, b = Box(0, 0, 10, 10, score=0.9), Box(1, 1, 11, 11, score=0.5)
    assert nms([a, b]) == [a]
    assert match([a], [b]) == (1, 0, 0)
    assert match([], [b]) == (0, 0, 1)


def test_gaps_on_sku110k(tmp_path):
    photos = load_sku110k(F.write_sku110k(tmp_path / "sku"))
    found = [gaps.find(p.products) for p in photos]
    # Both have the gap left of the bottom row's last facing; the second also lost a whole facing.
    assert [len(g) for g in found] == [1, 1]
    assert found[1][0].w > found[0][0].w
    res = scale.run(photos, Labels(), tmp_path / "reports")
    assert res["imagesWithGap"]["dataset"] == 2 and res["gapMatch"]["recall"] == 1.0
    assert (tmp_path / "reports" / "gaps-labels.md").exists()
