"""Product crop embeddings, to tell which item sits in a facing.

This is the Few-Shot Product Recognition step in Metropolis Microservices: embed each
product crop, embed a few reference images per item, and give each crop the item of its
nearest reference. Two embedders:

  retail-recognition  NVIDIA Retail Object Recognition (TAO, nvidia/tao/retail_object_recognition,
                      deployable_v2.0, a decrypted ONNX). 224x224 RGB scaled to 0..1, the
                      preprocessing its DeepStream config gives (net-scale-factor 1/255, no
                      offsets). Fetch it with exercises/04-shelf/fetch/retail_recognition.py
  color               a color and shape signature built with OpenCV: a hue and saturation histogram and a
                      small grayscale thumbnail. No model; it runs anywhere, including CI, and
                      is a fair baseline on packaging that differs by color

Embeddings are L2-normalized, so the dot product is cosine similarity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RECOGNITION_DIR = ROOT / "models" / "retail-object-recognition"


class Embedder(Protocol):
    name: str
    version: str

    def embed(self, crops: list[np.ndarray]) -> np.ndarray: ...


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


class Color:
    name = "color-signature"
    version = "1"

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        out = []
        for c in crops:
            c = cv2.resize(c, (48, 96), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            # Hue and saturation only, so a change of light doesn't change the item.
            hist = cv2.calcHist([hsv], [0, 1], None, [18, 3], [0, 180, 0, 256]).ravel()
            hist = _unit(np.sqrt(cv2.GaussianBlur(hist.reshape(18, 3), (1, 3), 0).ravel()))
            thumb = cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (8, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            thumb = _unit(thumb - thumb.mean())
            out.append(np.concatenate([hist, 0.5 * thumb]))
        return _unit(np.asarray(out, dtype=np.float32))


class RetailRecognition:
    name = "retail-object-recognition"
    version = "deployable_v2.0"

    def __init__(self, folder: Path = RECOGNITION_DIR, provider: str = "cpu", output: str | None = None) -> None:
        import onnxruntime as ort

        models = sorted(folder.rglob("*.onnx"))
        if not models:
            raise FileNotFoundError(f"no .onnx under {folder}. Run exercises/04-shelf/fetch/retail_recognition.py first.")
        providers = {"cpu": ["CPUExecutionProvider"], "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"], "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"]}[provider]
        self.session = ort.InferenceSession(str(models[0]), providers=[p for p in providers if p in ort.get_available_providers()])
        self.input = self.session.get_inputs()[0]
        self.output = output or self._pick_output()

    def _pick_output(self) -> str:
        outs = self.session.get_outputs()
        for o in outs:
            if "emb" in o.name.lower() or "feat" in o.name.lower():
                return o.name
        # The embedding is the widest 2-D output that isn't the class head (315 classes in v2.0).
        two_d = [o for o in outs if len(o.shape) == 2 and isinstance(o.shape[-1], int) and o.shape[-1] != 315]
        return (two_d or outs)[0].name

    def describe(self) -> str:
        lines = [f"providers: {', '.join(self.session.get_providers())}", "inputs:"]
        lines += [f"  {i.name} {i.shape} {i.type}" for i in self.session.get_inputs()]
        lines.append("outputs:")
        lines += [f"  {o.name} {o.shape} {o.type}{'  <- embedding' if o.name == self.output else ''}" for o in self.session.get_outputs()]
        return "\n".join(lines)

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        h, w = 224, 224
        vecs = []
        for c in crops:
            rgb = cv2.cvtColor(cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            vecs.append(self.session.run([self.output], {self.input.name: x})[0].reshape(-1))
        return _unit(np.asarray(vecs, dtype=np.float32))


EMBEDDERS = ("color", "retail-recognition")


def make(name: str, provider: str = "cpu") -> Embedder:
    if name == "color":
        return Color()
    if name == "retail-recognition":
        return RetailRecognition(provider=provider)
    raise ValueError(f"unknown embedder {name}; expected one of {', '.join(EMBEDDERS)}")
