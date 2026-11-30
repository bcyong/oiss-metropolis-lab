"""NVIDIA PeopleNet, from the shared lab/detectors, as the frame -> boxes callable that redact.py uses.

PeopleNet finds people, bags and faces. Exercise 5 keeps the face boxes and the person boxes,
and blurs faces (and the head of every person) before any frame is stored or sent out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lab.detectors.boxes import Detection
from lab.detectors.models import SPECS, Detector, find_onnx

SPEC = SPECS["peoplenet"]


class FaceDetector:
    """Callable frame -> PeopleNet boxes. provider is cpu, coreml or cuda."""

    name = f"NVIDIA {SPEC.name}"

    def __init__(self, provider: str = "cpu", onnx_path: Path | None = None, detector: Detector | None = None) -> None:
        self.detector = detector or Detector(SPEC, provider, onnx_path or find_onnx(SPEC))

    @property
    def provenance(self) -> dict[str, str]:
        """What goes in the Evidence record's provenance, as in exercise 1's records."""
        return SPEC.provenance

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        boxes, _ms = self.detector.infer(frame_bgr)
        return boxes
