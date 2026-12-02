"""Blur people in store video before any frame is stored or sent to a hosted model.

Fail closed: every frame of a clip that needs blurring goes through the detector, and boxes
are held for a few frames after they were last seen, so a person the detector misses for a
frame or two stays blurred. Each box is grown by a margin, then pixelated and smoothed, which
is harder to undo than a Gaussian blur alone. Person boxes cover the whole body; face boxes are
grown more, since a face the person box missed is the part that identifies someone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .people import Box


@dataclass
class Redactor:
    margin: float = 0.15  # grow person boxes by this share of their size on each side
    face_margin: float = 0.5
    hold: int = 6  # frames a box stays blurred after it was last detected
    _held: list[tuple[Box, int]] = field(default_factory=list)

    def reset(self) -> None:
        self._held = []

    def update(self, boxes: list[Box]) -> list[Box]:
        """Take this frame's detections and return every box to blur, including held ones."""
        aged = [(b, age + 1) for b, age in self._held if age + 1 <= self.hold]
        self._held = [(b, 0) for b in boxes] + aged
        return [b for b, _ in self._held]

    def apply(self, frame: np.ndarray, boxes: list[Box]) -> np.ndarray:
        """A copy of frame with every box pixelated."""
        out = frame.copy()
        h, w = out.shape[:2]
        for b in boxes:
            m = self.face_margin if b.label == "face" else self.margin
            bw, bh = b.x2 - b.x1, b.y2 - b.y1
            x1 = int(max(0, np.floor(b.x1 - m * bw)))
            y1 = int(max(0, np.floor(b.y1 - m * bh)))
            x2 = int(min(w, np.ceil(b.x2 + m * bw)))
            y2 = int(min(h, np.ceil(b.y2 + m * bh)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            roi = out[y1:y2, x1:x2]
            block = max(6, min(x2 - x1, y2 - y1) // 8)
            small = cv2.resize(roi, (max(1, (x2 - x1) // block), max(1, (y2 - y1) // block)), interpolation=cv2.INTER_AREA)
            mosaic = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            k = block | 1
            out[y1:y2, x1:x2] = cv2.GaussianBlur(mosaic, (k, k), 0)
        return out
