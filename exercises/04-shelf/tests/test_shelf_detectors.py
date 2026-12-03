"""Exercise 4: the Grounding DINO detector, with the model swapped for a fake one."""

from __future__ import annotations

import json

import numpy as np
import pytest

from shelf import detectors, gaps, scale
from shelf.boxes import EMPTY, PRICE, PRODUCT, Box, match, nms
from shelf.dataset import ShelfPhoto, load_sku110k
from shelf.detectors import Cache, GroundingDino, Labels, phrases

import shelf_fixture as F

PHOTO = ShelfPhoto("p", None, 200, 150)  # type: ignore[arg-type]
IMAGE = np.zeros((150, 200, 3), np.uint8)
IMAGE[:, :, 0] = 255  # blue in BGR, so the detector's RGB copy is red


class FakeModel:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, rgb, labels):
        self.calls.append((rgb.copy(), list(labels)))
        return [
            ((10, 20, 50, 120), "product", 0.8),
            ((12, 21, 51, 119), "product", 0.5),  # the same product twice: NMS keeps one
            ((60, 20, 140, 120), "empty shelf", 0.6),
            ((150, 10, 190, 30), "price tag", 0.4),
            ((-30, 100, 260, 200), "product", 0.7),  # runs off the photo: clipped to it
            ((300, 300, 320, 320), "product", 0.9),  # wholly off the photo: dropped
        ]


def test_prompt_phrases():
    assert phrases("product . empty shelf") == ["product", "empty shelf"]
    assert phrases("Product. Empty Shelf. price tag.") == ["product", "empty shelf", "price tag"]
    with pytest.raises(ValueError):
        phrases(" . ")


def test_grounding_dino_reads_classes_and_clips(tmp_path):
    model = FakeModel()
    det = GroundingDino(prompt="product . empty shelf . price tag", tiles=0, infer=model, cache=Cache(tmp_path))
    boxes = det.detect(IMAGE, PHOTO)
    rgb, labels = model.calls[0]
    assert labels == ["product", "empty shelf", "price tag"]
    assert tuple(rgb[0, 0]) == (0, 0, 255)  # the model gets RGB, not OpenCV's BGR
    assert sorted(b.label for b in boxes) == sorted([PRODUCT, PRODUCT, EMPTY, PRICE])
    clipped = [b for b in boxes if b.score == 0.7][0]
    assert (clipped.x1, clipped.x2, clipped.y2) == (0, 200, 150)
    assert det.version == detectors.MODEL_REPO


def test_grounding_dino_reuses_its_cache(tmp_path):
    model = FakeModel()
    det = GroundingDino(tiles=0, infer=model, cache=Cache(tmp_path))
    boxes = det.detect(IMAGE, PHOTO)
    assert det.detect(IMAGE, PHOTO) == boxes and len(model.calls) == 1
    # A new run (a new detector) on the same photo reads the kept detections, not the model.
    again = FakeModel()
    assert GroundingDino(tiles=0, infer=again, cache=Cache(tmp_path)).detect(IMAGE, PHOTO) == boxes
    assert again.calls == []
    # A different threshold is a different question, so it runs the model.
    GroundingDino(threshold=0.2, tiles=0, infer=again, cache=Cache(tmp_path)).detect(IMAGE, PHOTO)
    assert len(again.calls) == 1
    # So is a different tiling.
    GroundingDino(threshold=0.2, tiles=2, infer=again, cache=Cache(tmp_path)).detect(IMAGE, PHOTO)
    assert len(again.calls) > 2
    kept = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert {"box", "text", "score"} <= set(kept[0])


def test_grounding_dino_says_how_to_get_the_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch/grounding_dino.py"):
        detectors.OnnxGroundingDino(folder=tmp_path)


def test_tiles_cover_the_photo_with_overlap():
    assert detectors.tile_starts(100, 100) == [0]
    assert detectors.tile_starts(100, 150) == [0]
    starts = detectors.tile_starts(1000, 400)
    assert starts[0] == 0 and starts[-1] == 600
    assert all(b - a <= 400 * (1 - detectors.OVERLAP) for a, b in zip(starts, starts[1:]))
    # Four tiles across a 3000 px short side, each sharing a quarter with the next.
    size = detectors.tile_size(4000, 3000, 4)
    assert size == 924 and len(detectors.tile_starts(3000, size)) == 4
    assert detectors.tile_size(4000, 3000, 1) == 3000


class TileModel:
    """Finds one product in the middle of every tile, and one cut off at the tile's right edge."""

    def __init__(self) -> None:
        self.tiles = []

    def __call__(self, rgb, labels):
        h, w = rgb.shape[:2]
        self.tiles.append((h, w))
        return [
            ((w * 0.4, h * 0.4, w * 0.6, h * 0.6), "product", 0.9),
            ((w * 0.9, h * 0.4, w, h * 0.6), "product", 0.8),
            ((w * 0.9, h * 0.1, w, h * 0.2), "empty shelf", 0.7),
        ]


def test_tiled_detection_puts_boxes_back_and_drops_cut_products():
    rgb = np.zeros((300, 400, 3), np.uint8)
    model = TileModel()
    raw = detectors.tiled(model, rgb, ["product"], tiles=2)
    size = detectors.tile_size(400, 300, 2)
    assert set(model.tiles) == {(size, size)}  # square tiles, so the model's square input doesn't squash them
    xs, ys = detectors.tile_starts(400, size), detectors.tile_starts(300, size)
    assert len(model.tiles) == len(xs) * len(ys)
    products = [b for b, t, _ in raw if t == "product"]
    centers = {(round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2)) for b in products}
    assert centers >= {(x + size // 2, y + size // 2) for x in xs for y in ys}  # in the photo's pixels
    # The product cut off at a tile's right edge is kept only where that edge is the photo's.
    cut = [b for b in products if b[2] - b[0] < size * 0.15]
    assert cut and all(round(b[2]) == 400 for b in cut)
    # Empty shelf isn't dropped at an edge: it can run on past any tile.
    assert sum(t == "empty shelf" for _, t, _ in raw) == len(model.tiles)
    # tiles=0 runs the whole photo once.
    whole = TileModel()
    detectors.tiled(whole, rgb, ["product"], tiles=0)
    assert whole.tiles == [(300, 400)]


def test_make_knows_the_detectors(tmp_path):
    assert isinstance(detectors.make("labels"), Labels)
    det = detectors.make("grounding-dino", tmp_path, prompt="product", provider="cpu", tiles=3)
    assert isinstance(det, GroundingDino) and det.cache.folder == tmp_path / "grounding-dino"
    with pytest.raises(ValueError, match="retail-object-detection"):
        detectors.make("retail-object-detection")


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
    assert (tmp_path / "reports" / "gaps.md").exists()


def test_reading_the_raw_model_output():
    # [CLS] product . empty shelf . [SEP]  ->  product is token 1, empty shelf tokens 3 and 4
    ids = [101, 7, 5, 8, 9, 5, 102]
    spans = detectors.phrase_spans(ids, dot=5, special={101, 102})
    assert spans == [[1], [3, 4]]
    big, low = 5.0, -5.0
    logits = np.full((3, 7), low)
    logits[0, 1] = big  # query 0: product
    logits[1, 4] = big  # query 1: empty shelf (its second token)
    logits[1, 1] = 0.0  # ... and half sure it's a product too: empty shelf wins
    boxes = np.array([[0.25, 0.5, 0.1, 0.2], [0.5, 0.5, 0.2, 0.4], [0.9, 0.9, 0.1, 0.1]])
    raw = detectors.read_outputs(logits, boxes, spans, ["product", "empty shelf"], 200, 100, 0.3)
    assert [t for _, t, _ in raw] == ["product", "empty shelf"]  # query 2 is below the threshold
    (x1, y1, x2, y2), _, score = raw[0]
    assert (round(x1), round(y1), round(x2), round(y2)) == (40, 40, 60, 60) and score > 0.99
