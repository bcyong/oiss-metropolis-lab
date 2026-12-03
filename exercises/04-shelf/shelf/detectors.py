"""Product and empty-space detectors for shelf photos.

  labels          the dataset's own product boxes. Not a model: it checks the planogram
                  logic on its own, and scores 1.0 by definition
  grounding-dino  Grounding DINO (IDEA Research, Apache 2.0), run on your own machine on
                  ONNX Runtime: open-vocabulary detection from a text prompt, asked for
                  products and empty shelf space. It is the open model NVIDIA's NV Grounding
                  DINO and TAO Grounding DINO are built on

NVIDIA's hosted NV Grounding DINO and Retail Object Detection endpoints on build.nvidia.com
are deprecated (asset uploads answer HTTP 410), and the TAO Grounding DINO model runs only
in TAO Toolkit or TensorRT, so neither runs on a Mac.

The model is Hugging Face's ONNX export of grounding-dino-tiny, which
`exercises/04-shelf/fetch/grounding_dino.py` downloads to models/grounding-dino-tiny/. Its input is
a fixed 800x800, and a whole shelf photo shrunk that far leaves products too small to find, so the
photo is cut into overlapping square tiles (`tiles` across its short side), each tile is run on
its own, and the boxes are put back together. It runs with CUDA on an NVIDIA GPU or on the CPU;
Core ML can't build this model, so on a Mac it runs on the CPU. Every photo's detections are kept
under the cache folder, so a rerun doesn't run the model again.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Protocol, Sequence

import cv2
import numpy as np

from .boxes import EMPTY, PRICE, PRODUCT, Box, nms
from .dataset import ShelfPhoto

MODEL_REPO = "onnx-community/grounding-dino-tiny-ONNX"  # where fetch/grounding_dino.py gets it
MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "grounding-dino-tiny"
DEFAULT_PROMPT = "product . empty shelf"
DEFAULT_THRESHOLD = 0.15
DEFAULT_TILES = 4  # tiles across the photo's short side
OVERLAP = 0.25  # of a tile, shared with its neighbor
EDGE = 0.02  # a product box this close to a tile edge that's inside the photo is cut off: its neighbor has it whole

# One detection: (x1, y1, x2, y2) in pixels, the text the model matched, its score.
Raw = tuple[tuple[float, float, float, float], str, float]
Infer = Callable[[np.ndarray, Sequence[str]], list[Raw]]


class Detector(Protocol):
    name: str
    version: str

    def detect(self, image: np.ndarray, photo: ShelfPhoto) -> list[Box]: ...


class Labels:
    """The dataset's product boxes, whatever the pixels say."""

    name = "labels"
    version = "dataset"

    def detect(self, image: np.ndarray, photo: ShelfPhoto) -> list[Box]:
        return list(photo.products)


def _label(text: str) -> str:
    t = text.lower()
    if "empty" in t or "gap" in t:
        return EMPTY
    if "price" in t or "tag" in t:
        return PRICE
    return PRODUCT


def phrases(prompt: str) -> list[str]:
    """The classes in a Grounding DINO prompt: 'product . empty shelf' -> ['product', 'empty shelf']."""
    out = [p.strip().lower() for p in prompt.split(".")]
    out = [p for p in out if p]
    if not out:
        raise ValueError("the Grounding DINO prompt names no classes; split them with ' . '")
    return out


class Cache:
    """Detections on disk, keyed by the model, its settings and the image, so a rerun costs nothing."""

    def __init__(self, folder: Path | str | None) -> None:
        self.folder = Path(folder) if folder else None

    @staticmethod
    def key(*parts: bytes | str) -> str:
        h = hashlib.sha256()
        for p in parts:
            h.update(p if isinstance(p, bytes) else p.encode())
            h.update(b"\0")
        return h.hexdigest()[:32]

    def get(self, key: str) -> list[Raw] | None:
        if self.folder is None:
            return None
        p = self.folder / f"{key}.json"
        if not p.exists():
            return None
        return [(tuple(d["box"]), d["text"], d["score"]) for d in json.loads(p.read_text())]  # type: ignore[misc]

    def put(self, key: str, raw: list[Raw]) -> None:
        if self.folder is None:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        doc = [{"box": [round(v, 2) for v in b], "text": t, "score": round(s, 4)} for b, t, s in raw]
        (self.folder / f"{key}.json").write_text(json.dumps(doc))


def phrase_spans(input_ids: Sequence[int], dot: int, special: set[int]) -> list[list[int]]:
    """Token positions of each phrase in a tokenized prompt like '[CLS] product . empty shelf . [SEP]'."""
    spans: list[list[int]] = [[]]
    for i, t in enumerate(input_ids):
        if t == dot:
            spans.append([])
        elif t not in special:
            spans[-1].append(i)
    return [s for s in spans if s]


def read_outputs(logits: np.ndarray, boxes: np.ndarray, spans: list[list[int]], labels: Sequence[str], width: int, height: int, threshold: float) -> list[Raw]:
    """Grounding DINO's raw answer for one image, as detections.

    logits are (queries, tokens) before the sigmoid, boxes (queries, 4) as center x, center y,
    width and height in fractions of the image. Each query takes the prompt phrase it
    scores highest on, its score being that phrase's best token.
    """
    probs = 1.0 / (1.0 + np.exp(-logits))
    per_phrase = np.stack([probs[:, s].max(axis=1) for s in spans], axis=1)
    best = per_phrase.argmax(axis=1)
    scores = per_phrase.max(axis=1)
    out: list[Raw] = []
    for q in np.flatnonzero(scores > threshold):
        cx, cy, w, h = boxes[q]
        out.append((
            (float((cx - w / 2) * width), float((cy - h / 2) * height), float((cx + w / 2) * width), float((cy + h / 2) * height)),
            labels[int(best[q])] if int(best[q]) < len(labels) else "",
            float(scores[q]),
        ))
    return out


class OnnxGroundingDino:
    """Grounding DINO on ONNX Runtime: one tile in, raw detections out. Loaded on first use."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, folder: Path = MODEL_DIR, provider: str = "cpu", threshold: float = DEFAULT_THRESHOLD) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        from lab.detectors import check_session, parse_provider, providers_for

        model = folder / "onnx" / "model.onnx"
        if not model.exists():
            raise FileNotFoundError(f"no {model}. Run: uv run python exercises/04-shelf/fetch/grounding_dino.py")
        if parse_provider(provider)[0] == "coreml":
            print("Grounding DINO runs on the CPU: Core ML can't build this model")
            provider = "cpu"
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # errors only
        self.session = ort.InferenceSession(str(model), opts, providers=providers_for(provider))
        check_session(self.session, provider)
        self.providers = self.session.get_providers()
        shape = {i.name: i.shape for i in self.session.get_inputs()}["pixel_values"]
        self.size = (int(shape[3]), int(shape[2]))  # the export's fixed input, 800x800
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.dot = self.tokenizer.token_to_id(".")
        self.special = {self.tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]")}
        self.threshold = threshold

    def __call__(self, rgb: np.ndarray, labels: Sequence[str]) -> list[Raw]:
        h, w = rgb.shape[:2]
        # The prompt as Hugging Face's processor writes it: 'product. empty shelf.'
        ids = np.array([self.tokenizer.encode(". ".join(labels) + ".").ids], np.int64)
        shrink = w > self.size[0] or h > self.size[1]
        x = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
        x = ((x.astype(np.float32) / 255.0 - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
        logits, boxes = self.session.run(None, {
            "pixel_values": x, "input_ids": ids, "token_type_ids": np.zeros_like(ids),
            "attention_mask": np.ones_like(ids), "pixel_mask": np.ones((1, self.size[1], self.size[0]), np.int64),
        })
        spans = phrase_spans(ids[0].tolist(), self.dot, self.special)
        return read_outputs(logits[0][:, : ids.shape[1]], boxes[0], spans, labels, w, h, self.threshold)


def tile_starts(length: int, size: int, overlap: float = OVERLAP) -> list[int]:
    """Where tiles of `size` start along a side of `length`, evenly spread, neighbors sharing at least `overlap`."""
    if size >= length:
        return [0]
    n = math.ceil((length - size) / (size * (1 - overlap))) + 1
    return [round(i * (length - size) / (n - 1)) for i in range(n)]


def tile_size(width: int, height: int, tiles: int, overlap: float = OVERLAP) -> int:
    """The side of a square tile, so that `tiles` of them, overlapping, span the photo's short side."""
    short = min(width, height)
    return short if tiles <= 1 else math.ceil(short / (tiles - (tiles - 1) * overlap))


def tiled(infer: Infer, rgb: np.ndarray, labels: Sequence[str], tiles: int) -> list[Raw]:
    """Run the model on overlapping square tiles and put the detections back in the photo's pixels.

    tiles=0 runs the whole photo at once, squeezed to the model's square input. A product cut off by
    a tile edge inside the photo is dropped, since the overlap gives the next tile all of it.
    """
    h, w = rgb.shape[:2]
    if tiles <= 0:
        return infer(rgb, labels)
    size = tile_size(w, h, tiles)
    edge = EDGE * size
    out: list[Raw] = []
    for y in tile_starts(h, size):
        for x in tile_starts(w, size):
            for (x1, y1, x2, y2), text, score in infer(rgb[y : y + size, x : x + size], labels):
                cut = (x1 < edge and x > 0) or (y1 < edge and y > 0) or (x2 > size - edge and x + size < w) or (y2 > size - edge and y + size < h)
                if cut and _label(text) == PRODUCT:
                    continue
                out.append(((x1 + x, y1 + y, x2 + x, y2 + y), text, score))
    return out


class GroundingDino:
    """Open-vocabulary detection: products and empty shelf space from a text prompt."""

    name = "grounding-dino"
    version = MODEL_REPO

    def __init__(
        self,
        prompt: str = DEFAULT_PROMPT,
        threshold: float = DEFAULT_THRESHOLD,
        tiles: int = DEFAULT_TILES,
        provider: str = "cpu",
        cache: Cache | None = None,
        infer: Infer | None = None,
    ) -> None:
        self.labels = phrases(prompt)
        self.threshold = threshold
        self.tiles = tiles
        self.provider = provider
        self.cache = cache or Cache(None)
        self._infer = infer

    @property
    def infer(self) -> Infer:
        if self._infer is None:
            self._infer = OnnxGroundingDino(provider=self.provider, threshold=self.threshold)
        return self._infer

    def params(self) -> dict:
        return {"labels": self.labels, "threshold": self.threshold, "tiles": self.tiles}

    def detect(self, image: np.ndarray, photo: ShelfPhoto) -> list[Box]:
        h, w = image.shape[:2]
        key = Cache.key(self.name, self.version, json.dumps(self.params(), sort_keys=True), f"{w}x{h}", np.ascontiguousarray(image).tobytes())
        raw = self.cache.get(key)
        if raw is None:
            raw = tiled(self.infer, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), self.labels, self.tiles)
            self.cache.put(key, raw)
        boxes = []
        for (x1, y1, x2, y2), text, score in raw:
            box = Box(x1, y1, x2, y2, _label(text), score).clip(w, h)
            if box.area > 0:
                boxes.append(box)
        # Neighboring tiles find the same product twice in their overlap.
        return nms(boxes, 0.5 if self.tiles > 0 else 0.7)


DETECTORS = ("labels", "grounding-dino")


def make(name: str, cache_dir: Path | None = None, **kw) -> Detector:
    if name == "labels":
        return Labels()
    if name == "grounding-dino":
        return GroundingDino(cache=Cache(cache_dir / name if cache_dir else None), **kw)
    raise ValueError(f"unknown detector {name}; expected one of {', '.join(DETECTORS)}")
