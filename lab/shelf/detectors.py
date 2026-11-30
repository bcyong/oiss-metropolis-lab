"""Product and empty-space detectors for shelf photos.

  labels                   the dataset's own product boxes. Not a model: it checks the
                           planogram logic on its own, and scores 1.0 by definition
  grounding-dino           NVIDIA NV Grounding DINO on build.nvidia.com: open-vocabulary
                           detection from a text prompt, commercial license. Asked for
                           products and empty shelf space
  retail-object-detection  NVIDIA Retail Object Detection on build.nvidia.com: a fixed-class
                           detector trained for retail items, one class (retail item)

Both hosted models answer with a zip whose JSON layout isn't documented. parse_detections
reads every common box layout it finds in it, and the raw zip is kept under the cache
folder so you can look at the real thing (`python -m lab.shelf raw <zip>`) and rerun
without calling the API again.

Retail Object Detection's API takes video only (input_video), so a photo goes up as a one
second still clip. NV Grounding DINO's examples send video too; a photo goes up as a JPEG
first and as a still clip if the API refuses it.
"""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterator, Protocol

import cv2
import numpy as np

from .boxes import EMPTY, PRICE, PRODUCT, Box, nms
from .dataset import ShelfPhoto
from .nvcf import Cache, Client, NvcfError

GROUNDING_DINO_URL = "https://ai.api.nvidia.com/v1/cv/nvidia/nv-grounding-dino"
RETAIL_DETECTION_URL = "https://ai.api.nvidia.com/v1/cv/nvidia/retail-object-detection"
DEFAULT_PROMPT = "product . empty shelf"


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


_BOX_KEYS = ("bbox", "box", "bounding_box", "boundingBox", "bboxes", "boxes")
_LABEL_KEYS = ("label", "phrase", "class", "class_name", "category", "name", "type")
_SCORE_KEYS = ("score", "confidence", "conf", "prob", "probability")
_DIRECT = ("x1", "xmin", "left", "w", "width")


def _numbers(v: Any) -> list[float] | None:
    if isinstance(v, (list, tuple)) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v):
        return [float(x) for x in v]
    if isinstance(v, dict):
        for keys in (("x1", "y1", "x2", "y2"), ("xmin", "ymin", "xmax", "ymax"), ("left", "top", "right", "bottom")):
            if all(k in v for k in keys):
                return [float(v[k]) for k in keys]
        for keys in (("x", "y", "w", "h"), ("x", "y", "width", "height")):
            if all(k in v for k in keys):
                x, y, w, h = (float(v[k]) for k in keys)
                return [x, y, x + w, y + h]
    return None


def _raw_boxes(node: Any, label: str = "", depth: int = 0) -> Iterator[tuple[list[float], str, float, bool]]:
    """(coords, label, score, explicit_xyxy) for every box-like thing in a JSON tree."""
    if depth > 12:
        return
    if isinstance(node, list):
        for v in node:
            yield from _raw_boxes(v, label, depth + 1)
        return
    if not isinstance(node, dict):
        return
    lab = next((str(node[k]) for k in _LABEL_KEYS if isinstance(node.get(k), str)), label)
    score = next((float(node[k]) for k in _SCORE_KEYS if isinstance(node.get(k), (int, float))), 1.0)
    used: set[str] = set()
    for k in _BOX_KEYS:
        if k not in node:
            continue
        v = node[k]
        nums = _numbers(v)
        if nums is not None:
            yield nums, lab, score, isinstance(v, dict)
            used.add(k)
        elif isinstance(v, list) and v and _numbers(v[0]) is not None and not isinstance(v[0], dict):
            # parallel lists: boxes with their labels and scores beside them
            labels = next((node[x] for x in ("labels", "phrases", "classes") if isinstance(node.get(x), list)), [])
            scores = next((node[x] for x in ("scores", "confidences") if isinstance(node.get(x), list)), [])
            for i, b in enumerate(v):
                nb = _numbers(b)
                if nb is not None:
                    yield nb, str(labels[i]) if i < len(labels) else lab, float(scores[i]) if i < len(scores) else score, False
            used.add(k)
    if not used and any(k in node for k in _DIRECT):
        direct = _numbers(node)
        if direct is not None:
            yield direct, lab, score, True
            return
    for k, v in node.items():
        if k not in used and isinstance(v, (dict, list)):
            yield from _raw_boxes(v, lab, depth + 1)


def parse_detections(doc: Any, width: int, height: int, box_format: str = "auto") -> list[Box]:
    """Boxes in pixels from a detector's JSON answer.

    box_format is xyxy, xywh, cxcywh or auto. auto takes xyxy when every list-form box has
    x2 > x1 and y2 > y1, and xywh otherwise. Coordinates all at or below 1.0 are taken as
    fractions of the image size.
    """
    raw = list(_raw_boxes(doc))
    if not raw:
        return []
    lists = [r for r in raw if not r[3]]
    fmt = box_format
    if fmt == "auto":
        fmt = "xyxy" if all(c[2] > c[0] and c[3] > c[1] for c, *_ in lists) else "xywh"
    normalized = all(max(c) <= 1.0 for c, *_ in raw)
    sx, sy = (width, height) if normalized else (1.0, 1.0)
    boxes = []
    for c, lab, score, explicit in raw:
        a, b, c3, d = c
        if not explicit and fmt == "xywh":
            c3, d = a + c3, b + d
        elif not explicit and fmt == "cxcywh":
            a, b, c3, d = a - c3 / 2, b - d / 2, a + c3 / 2, b + d / 2
        box = Box(a * sx, b * sy, c3 * sx, d * sy, _label(lab), score).clip(width, height)
        if box.area > 0:
            boxes.append(box)
    return nms(boxes, 0.7)


def zip_json(body: bytes) -> list[Any]:
    """Every JSON document in a zip answer (or the body itself if it's plain JSON)."""
    try:
        return [json.loads(body)]
    except (ValueError, UnicodeDecodeError):
        pass
    docs = []
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        for name in sorted(z.namelist()):
            if name.lower().endswith((".json", ".jsonl", ".txt")):
                text = z.read(name).decode("utf-8", "replace")
                try:
                    docs.append(json.loads(text))
                except ValueError:
                    docs.extend(json.loads(line) for line in text.splitlines() if line.strip().startswith(("{", "[")))
    return docs


def jpeg(image: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def still_clip(image: np.ndarray, seconds: float = 1.0, fps: int = 10) -> bytes:
    """A short MP4 that shows one photo, for APIs that only take video."""
    h, w = image.shape[:2]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "still.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w - w % 2, h - h % 2))
        if not writer.isOpened():
            raise RuntimeError("OpenCV can't write MP4 here")
        frame = image[: h - h % 2, : w - w % 2]
        for _ in range(max(1, int(seconds * fps))):
            writer.write(frame)
        writer.release()
        return path.read_bytes()


class _Hosted:
    url = ""
    name = ""
    version = ""

    def __init__(self, client: Client | None = None, cache: Cache | None = None, box_format: str = "auto", max_side: int = 1600) -> None:
        self._client = client
        self.cache = cache or Cache(None)
        self.box_format = box_format
        self.max_side = max_side

    @property
    def client(self) -> Client:
        if self._client is None:
            self._client = Client()
        return self._client

    def _scaled(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = image.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        return (cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else image), s

    def _answer(self, image: np.ndarray) -> bytes:
        raise NotImplementedError

    def detect(self, image: np.ndarray, photo: ShelfPhoto) -> list[Box]:
        small, s = self._scaled(image)
        media = jpeg(small)
        key = Cache.key(self.name, self.version, json.dumps(self.params(), sort_keys=True), media)
        body = self.cache.get(key)
        if body is None:
            body = self._answer(small)
            self.cache.put(key, body)
        h, w = small.shape[:2]
        boxes = []
        for doc in zip_json(body):
            boxes.extend(parse_detections(doc, w, h, self.box_format))
        return [Box(b.x1 / s, b.y1 / s, b.x2 / s, b.y2 / s, b.label, b.score) for b in nms(boxes, 0.7)]

    def params(self) -> dict:
        return {}


class GroundingDino(_Hosted):
    url = GROUNDING_DINO_URL
    name = "nv-grounding-dino"
    version = "hosted"

    def __init__(self, prompt: str = DEFAULT_PROMPT, threshold: float = 0.3, **kw) -> None:
        super().__init__(**kw)
        self.prompt = prompt
        self.threshold = threshold

    def params(self) -> dict:
        return {"prompt": self.prompt, "threshold": self.threshold}

    def body(self, asset_id: str, mime: str) -> dict:
        return {
            "model": "Grounding-Dino",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                        {"type": "media_url", "media_url": {"url": f"data:{mime};asset_id,{asset_id}"}},
                    ],
                }
            ],
            "threshold": self.threshold,
        }

    def _answer(self, image: np.ndarray) -> bytes:
        asset = self.client.upload(jpeg(image), "image/jpeg", "Shelf photo")
        try:
            return self.client.invoke(self.url, self.body(asset, "image/jpeg"), asset)
        except NvcfError as e:
            if e.status not in (400, 415, 422):
                raise
        asset = self.client.upload(still_clip(image), "video/mp4", "Shelf photo as a still clip")
        return self.client.invoke(self.url, self.body(asset, "video/mp4"), asset)


class RetailObjectDetection(_Hosted):
    url = RETAIL_DETECTION_URL
    name = "retail-object-detection"
    version = "hosted"

    def __init__(self, threshold: float = 0.5, **kw) -> None:
        super().__init__(**kw)
        self.threshold = threshold

    def params(self) -> dict:
        return {"threshold": self.threshold}

    def _answer(self, image: np.ndarray) -> bytes:
        asset = self.client.upload(still_clip(image), "video/mp4", "Shelf photo as a still clip")
        return self.client.invoke(self.url, {"input_video": asset, "threshold": self.threshold}, asset)

    def detect(self, image: np.ndarray, photo: ShelfPhoto) -> list[Box]:
        # One class, retail item: everything it finds is a product.
        return [Box(b.x1, b.y1, b.x2, b.y2, PRODUCT, b.score) for b in super().detect(image, photo)]


DETECTORS = ("labels", "grounding-dino", "retail-object-detection")


def make(name: str, cache_dir: Path | None = None, **kw) -> Detector:
    cache = Cache(cache_dir / name if cache_dir else None)
    if name == "labels":
        return Labels()
    if name == "grounding-dino":
        return GroundingDino(cache=cache, **kw)
    if name == "retail-object-detection":
        kw.pop("prompt", None)
        return RetailObjectDetection(cache=cache, **kw)
    raise ValueError(f"unknown detector {name}; expected one of {', '.join(DETECTORS)}")
