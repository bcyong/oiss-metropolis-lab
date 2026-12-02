"""People boxes for blurring and for each chunk's people counts.

The detector is NVIDIA PeopleNet or PeopleNet Transformer v2 from the lab's shared
lab.detectors; both find person, bag and face.
Exercise 6 uses its person and face boxes. Anything with a detect(frame) -> list[Box] method
works, which is how the tests run without the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Box:
    label: str  # person or face; other labels are ignored
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


class PeopleDetector(Protocol):
    name: str
    version: str

    def detect(self, frame_bgr: np.ndarray) -> list[Box]: ...


class PeopleNet:
    """NVIDIA PeopleNet or PeopleNet Transformer v2 on ONNX Runtime, through the lab's shared detector.

    Every box is kept, including boxes cut off by the frame edge: here a box is someone to blur
    and count in this camera's frame, not a floor position to merge across cameras as in
    exercise 1, so its frame-edge rule and floor offsets don't apply.
    """

    def __init__(self, model: str = "peoplenet", provider: str = "cpu") -> None:
        from lab.detectors.models import SPECS, Detector  # imported here so tests need no ONNX model

        spec = SPECS[model]
        self._detector = Detector(spec, provider)
        self.name = spec.name
        self.version = spec.version

    def detect(self, frame_bgr: np.ndarray) -> list[Box]:
        found, _ = self._detector.infer(frame_bgr)
        return [Box(d.label, d.score, d.x1, d.y1, d.x2, d.y2) for d in found if d.label in ("person", "face")]
