"""People boxes for blurring and for each chunk's people counts.

The detector is NVIDIA PeopleNet from exercise 1 (people_detection), which finds person, bag and face.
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
    """NVIDIA PeopleNet on ONNX Runtime, through exercise 1's detector."""

    def __init__(self, provider: str = "cpu") -> None:
        try:
            from people_detection.models import SPECS, Detector
        except ImportError as e:  # exercise 1 isn't on this checkout yet
            raise SystemExit(
                "Exercise 6 runs PeopleNet with exercise 1's people_detection package. Merge exercise 1 "
                "(PR #1) into this branch first, then fetch the model with "
                "`uv run python exercises/01-people-detection/fetch/peoplenet.py peoplenet`."
            ) from e
        spec = SPECS["peoplenet"]
        self._detector = Detector(spec, provider)
        self.name = spec.name
        self.version = spec.version

    def detect(self, frame_bgr: np.ndarray) -> list[Box]:
        found, _ = self._detector.infer(frame_bgr)
        return [Box(d.label, d.score, d.x1, d.y1, d.x2, d.y2) for d in found if d.label in ("person", "face")]
