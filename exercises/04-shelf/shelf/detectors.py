"""Product and empty-space detectors for shelf photos.

  labels          the dataset's own product boxes. Not a model: it checks the planogram
                  logic on its own, and scores 1.0 by definition
  grounding-dino  Grounding DINO (IDEA Research, Apache 2.0), run on your own machine
                  through Hugging Face Transformers and PyTorch: open-vocabulary detection
                  from a text prompt, asked for products and empty shelf space. It is the
                  open model NVIDIA's NV Grounding DINO and TAO Grounding DINO are built on

NVIDIA's hosted NV Grounding DINO and Retail Object Detection endpoints on build.nvidia.com
are deprecated (asset uploads answer HTTP 410), and the TAO Grounding DINO model runs only
in TAO Toolkit or TensorRT, so neither runs on a Mac.

Grounding DINO needs the lab's grounding-dino extra (PyTorch, torchvision and Transformers):

    uv run --extra grounding-dino python -m shelf run --detector grounding-dino

It runs on the Mac's GPU (MPS) when there is one, CUDA on an NVIDIA GPU, and the CPU
otherwise. The model's weights come from Hugging Face the first time, and every photo's
detections are kept under the cache folder, so a rerun doesn't run the model again.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Protocol, Sequence

import cv2
import numpy as np

from .boxes import EMPTY, PRICE, PRODUCT, Box, nms
from .dataset import ShelfPhoto

DEFAULT_MODEL = "IDEA-Research/grounding-dino-tiny"
DEFAULT_PROMPT = "product . empty shelf"
DEVICES = ("auto", "mps", "cuda", "cpu")
EXTRA = "grounding-dino"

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


def pick_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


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


class TransformersGroundingDino:
    """Grounding DINO through Hugging Face Transformers, loaded on first use."""

    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "auto", threshold: float = 0.3) -> None:
        # A few of the model's operations have no Metal kernel yet; let them run on the CPU.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as e:
            raise RuntimeError(
                f"Grounding DINO needs PyTorch and Transformers ({e.name} is missing). "
                f"Run it with `uv run --extra {EXTRA} python -m shelf ...`."
            ) from None
        self.torch = torch
        self.device = pick_device(device)
        self.threshold = threshold
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        tok = self.processor.tokenizer
        self.dot = tok.convert_tokens_to_ids(".")
        self.special = set(tok.all_special_ids)

    def __call__(self, rgb: np.ndarray, labels: Sequence[str]) -> list[Raw]:
        inputs = self.processor(images=[rgb], text=[list(labels)], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        spans = phrase_spans(inputs.input_ids[0].tolist(), self.dot, self.special)
        h, w = rgb.shape[:2]
        return read_outputs(
            outputs.logits[0].float().cpu().numpy(), outputs.pred_boxes[0].float().cpu().numpy(),
            spans, labels, w, h, self.threshold,
        )


class GroundingDino:
    """Open-vocabulary detection: products and empty shelf space from a text prompt."""

    name = "grounding-dino"

    def __init__(
        self,
        prompt: str = DEFAULT_PROMPT,
        threshold: float = 0.3,
        model: str = DEFAULT_MODEL,
        device: str = "auto",
        cache: Cache | None = None,
        infer: Infer | None = None,
    ) -> None:
        self.labels = phrases(prompt)
        self.threshold = threshold
        self.model = model
        self.device = device
        self.version = model
        self.cache = cache or Cache(None)
        self._infer = infer

    @property
    def infer(self) -> Infer:
        if self._infer is None:
            self._infer = TransformersGroundingDino(self.model, self.device, self.threshold)
        return self._infer

    def params(self) -> dict:
        return {"labels": self.labels, "threshold": self.threshold}

    def detect(self, image: np.ndarray, photo: ShelfPhoto) -> list[Box]:
        h, w = image.shape[:2]
        key = Cache.key(self.name, self.model, json.dumps(self.params(), sort_keys=True), f"{w}x{h}", np.ascontiguousarray(image).tobytes())
        raw = self.cache.get(key)
        if raw is None:
            raw = self.infer(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), self.labels)
            self.cache.put(key, raw)
        boxes = []
        for (x1, y1, x2, y2), text, score in raw:
            box = Box(x1, y1, x2, y2, _label(text), score).clip(w, h)
            if box.area > 0:
                boxes.append(box)
        return nms(boxes, 0.7)


DETECTORS = ("labels", "grounding-dino")


def make(name: str, cache_dir: Path | None = None, **kw) -> Detector:
    if name == "labels":
        return Labels()
    if name == "grounding-dino":
        return GroundingDino(cache=Cache(cache_dir / name if cache_dir else None), **kw)
    raise ValueError(f"unknown detector {name}; expected one of {', '.join(DETECTORS)}")
