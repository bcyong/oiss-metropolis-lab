"""Appearance features for joining tracklets across cameras.

The main path is NVIDIA ReIdentificationNet from the TAO model zoo (ResNet50, trained on
Market-1501 plus synthetic people), run with ONNX Runtime: a 256x128 RGB crop in, an
embedding out, compared by cosine similarity. It is the re-identification model NVIDIA's
Multi-Camera Tracking microservice uses.

The fallback is a color histogram of the upper and lower body, which needs no model. It
is enough on rendered footage where clothes differ, and it keeps the tests and a first
run free of downloads.

Embeddings stay inside this process. OISS has no field for them, and the ShopperPath
schema rejects any appearance field, so they can't leave by accident either.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
REID_NAME = "ReIdentificationNet"
REID_VERSION = "deployable_v1.2"
REID_NGC = "nvidia/tao/reidentificationnet"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Embedder(Protocol):
    name: str
    version: str

    def embed(self, crops: list[np.ndarray]) -> np.ndarray: ...


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def crop(frame: np.ndarray, box: np.ndarray, pad: float = 0.05) -> np.ndarray | None:
    """Cut a person out of a BGR frame, a little padded, or None if too little is in view."""
    h, w = frame.shape[:2]
    x, y, bw, bh = box
    x1, y1 = int(max(0, x - pad * bw)), int(max(0, y - pad * bh))
    x2, y2 = int(min(w, x + bw * (1 + pad))), int(min(h, y + bh * (1 + pad)))
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None
    return frame[y1:y2, x1:x2]


def preprocess(crops: list[np.ndarray], size: tuple[int, int] = (128, 256)) -> np.ndarray:
    """BGR crops to the NCHW float tensor ReIdentificationNet takes: RGB, 256x128, ImageNet-normalized."""
    batch = []
    for c in crops:
        rgb = cv2.cvtColor(cv2.resize(c, size, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        batch.append(x.transpose(2, 0, 1))
    return np.stack(batch).astype(np.float32)


class ReIDNet:
    """ReIdentificationNet on ONNX Runtime. Tensor names and the batch size come from the file."""

    name = REID_NAME
    version = REID_VERSION

    def __init__(self, path: Path | None = None, provider: str = "cpu", session=None) -> None:
        if session is None:
            import onnxruntime as ort

            path = path or find_model()
            providers = {
                "cpu": ["CPUExecutionProvider"],
                "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
                "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            }[provider]
            available = set(ort.get_available_providers())
            session = ort.InferenceSession(str(path), providers=[p for p in providers if p in available])
        self.session = session
        inp = session.get_inputs()[0]
        self.input = inp.name
        shape = list(inp.shape)
        self.fixed_batch = shape[0] if isinstance(shape[0], int) else None
        self.size = (int(shape[3]) if isinstance(shape[3], int) else 128, int(shape[2]) if isinstance(shape[2], int) else 256)
        self.output = session.get_outputs()[0].name

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 0), dtype=np.float32)
        x = preprocess(crops, self.size)
        step = self.fixed_batch or 32
        outs = []
        for i in range(0, len(x), step):
            chunk = x[i : i + step]
            if self.fixed_batch and len(chunk) < self.fixed_batch:  # pad a fixed-batch model
                chunk = np.concatenate([chunk, np.zeros((self.fixed_batch - len(chunk), *chunk.shape[1:]), np.float32)])
                outs.append(self.session.run([self.output], {self.input: chunk})[0][: len(x) - i])
            else:
                outs.append(self.session.run([self.output], {self.input: chunk})[0])
        return normalize(np.concatenate(outs).reshape(len(x), -1))


class ColorHistogram:
    """HSV histograms of the upper and lower half of the crop, as a Hellinger-normalized vector."""

    name = "color-histogram"
    version = "0.1.0"

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        out = []
        for c in crops:
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            h = hsv.shape[0]
            parts = []
            for part in (hsv[int(0.15 * h) : int(0.55 * h)], hsv[int(0.55 * h) :]):
                hist = cv2.calcHist([part], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
                parts.append(hist / max(hist.sum(), 1.0))
            out.append(np.sqrt(np.concatenate(parts)))
        return normalize(np.asarray(out, dtype=np.float32))


def find_model(folder: Path | None = None) -> Path:
    folder = folder or MODELS_DIR / "reidentificationnet"
    found = sorted(folder.rglob("*.onnx")) if folder.exists() else []
    if not found:
        raise FileNotFoundError(
            f"no ReIdentificationNet .onnx in {folder}. Run `uv run python exercises/03-mtmc/fetch/reidentificationnet.py`, "
            "or pass --appearance color to use color histograms."
        )
    return found[0]


def describe(path: Path | None = None) -> str:
    import onnxruntime as ort

    path = path or find_model()
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    lines = [f"{REID_NAME} {REID_VERSION}: {path}"]
    lines += [f"  input  {i.name} {i.shape} {i.type}" for i in s.get_inputs()]
    lines += [f"  output {o.name} {o.shape} {o.type}" for o in s.get_outputs()]
    lines.append(f"  execution providers on this machine: {', '.join(ort.get_available_providers())}")
    return "\n".join(lines)


def read_frames(video: Path, wanted: set[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame, image) for the wanted frame numbers, decoding the video once in order."""
    if not wanted:
        return
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    last = max(wanted)
    try:
        for i in range(last + 1):
            if i in wanted:
                ok, frame = cap.read()
                if not ok:
                    return
                yield i, frame
            elif not cap.grab():
                return
    finally:
        cap.release()


@dataclass
class CropPlan:
    """Which frames to decode per camera, and which tracklet each crop belongs to."""

    by_frame: dict[int, list[tuple[int, np.ndarray]]]  # frame -> [(tracklet index, box)]


def plan_crops(tracklets, per_tracklet: int = 8, size: tuple[int, int] = (1920, 1080)) -> CropPlan:
    """Pick up to per_tracklet frames from each tracklet, spread out, skipping boxes cut by the image edge."""
    width, height = size
    by_frame: dict[int, list] = {}
    for i, t in enumerate(tracklets):
        frames, boxes = t.arrays()
        inside = (boxes[:, 0] > 2) & (boxes[:, 1] > 2) & (boxes[:, 0] + boxes[:, 2] < width - 2) & (boxes[:, 1] + boxes[:, 3] < height - 2)
        idx = np.flatnonzero(inside & (boxes[:, 3] >= 40))
        if not len(idx):
            idx = np.arange(len(frames))
        pick = idx[np.linspace(0, len(idx) - 1, min(per_tracklet, len(idx))).round().astype(int)]
        for j in np.unique(pick):
            by_frame.setdefault(int(frames[j]), []).append((i, boxes[j]))
    return CropPlan(by_frame)
