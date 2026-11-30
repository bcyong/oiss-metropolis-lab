"""NVIDIA PeopleNet for redaction: person and face boxes on ONNX Runtime.

PeopleNet (TAO, DetectNet_v2 on ResNet34) finds three classes, person, bag and face, in a
960x544 RGB frame scaled to 0..1. Its two outputs are grids over 16-pixel cells: a coverage
grid (how likely each class covers the cell) and a box grid (distances from the cell center
to the box edges, divided by 35). DeepStream's nvinfer decodes these; here it is written out.

This is the same model exercise 1 counts people with, and the same models/peoplenet/ folder
its fetch script fills. The decoder is kept small and local so this exercise runs on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # the repo root: models/ is shared with exercise 1
MODEL_DIR = ROOT / "models" / "peoplenet"
LABELS = ("person", "bag", "face")
INPUT_W, INPUT_H = 960, 544
STRIDE, NORM, OFFSET = 16, 35.0, 0.5


@dataclass(frozen=True)
class Box:
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def iou(a: Box, b: Box) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a.area + b.area - inter)


def nms(boxes: list[Box], threshold: float = 0.5) -> list[Box]:
    kept: list[Box] = []
    for b in sorted(boxes, key=lambda b: -b.score):
        if all(k.label != b.label or iou(k, b) < threshold for k in kept):
            kept.append(b)
    return kept


def decode(cov: np.ndarray, bbox: np.ndarray, image_size: tuple[int, int], thresholds: dict[str, float] | None = None) -> list[Box]:
    """cov is 1x3xHxW (or NHWC), bbox 1x12xHxW. image_size is (width, height) of the source frame."""
    thresholds = thresholds or {"person": 0.4, "bag": 0.4, "face": 0.15}
    cov = _nchw(cov, len(LABELS))
    bbox = _nchw(bbox, 4 * len(LABELS))
    _, _, gh, gw = cov.shape
    cx, cy = np.meshgrid((np.arange(gw) * STRIDE + OFFSET) / NORM, (np.arange(gh) * STRIDE + OFFSET) / NORM)
    sx, sy = image_size[0] / INPUT_W, image_size[1] / INPUT_H
    out: list[Box] = []
    for c, label in enumerate(LABELS):
        rows, cols = np.nonzero(cov[0, c] >= thresholds.get(label, 0.4))
        if rows.size == 0:
            continue
        o = bbox[0, 4 * c : 4 * c + 4][:, rows, cols]
        x1 = np.clip((cx[rows, cols] - o[0]) * NORM, 0, INPUT_W) * sx
        y1 = np.clip((cy[rows, cols] - o[1]) * NORM, 0, INPUT_H) * sy
        x2 = np.clip((cx[rows, cols] + o[2]) * NORM, 0, INPUT_W) * sx
        y2 = np.clip((cy[rows, cols] + o[3]) * NORM, 0, INPUT_H) * sy
        for k in range(rows.size):
            if x2[k] - x1[k] >= 3 and y2[k] - y1[k] >= 3:
                out.append(Box(label, float(cov[0, c, rows[k], cols[k]]), float(x1[k]), float(y1[k]), float(x2[k]), float(y2[k])))
    return nms(out)


def _nchw(t: np.ndarray, channels: int) -> np.ndarray:
    t = np.asarray(t, np.float32)
    if t.ndim == 3:
        t = t[None]
    if t.shape[1] == channels:
        return t
    if t.shape[-1] == channels:
        return t.transpose(0, 3, 1, 2)
    raise ValueError(f"expected {channels} channels in a tensor of shape {t.shape}")


def to_tensor(frame_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(frame_bgr, (INPUT_W, INPUT_H)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def find_model(folder: Path = MODEL_DIR) -> Path | None:
    found = sorted(folder.rglob("*.onnx")) if folder.exists() else []
    return found[0] if found else None


class PeopleNet:
    """Callable frame -> boxes. provider is cpu or coreml."""

    def __init__(self, model: Path | None = None, provider: str = "cpu") -> None:
        import onnxruntime as ort

        model = model or find_model()
        if model is None:
            raise FileNotFoundError(
                f"No PeopleNet ONNX model under {MODEL_DIR}. See exercises/05-lp-verify/README.md for where to get it."
            )
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if provider == "coreml" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model), providers=providers)
        self.input = self.session.get_inputs()[0].name
        self.name = "NVIDIA PeopleNet"
        self.version = model.parent.name if model.parent != MODEL_DIR else model.stem

    def __call__(self, frame_bgr: np.ndarray) -> list[Box]:
        outs = self.session.run(None, {self.input: to_tensor(frame_bgr)})
        cov, bbox = sorted(outs, key=lambda t: t.shape[1] if t.shape[1] in (3, 12) else t.shape[-1])
        h, w = frame_bgr.shape[:2]
        return decode(cov, bbox, (w, h))
