"""Decode PeopleNet Transformer (TAO DINO with a FAN-Small backbone) output into boxes.

The model returns a fixed set of object queries (900 in its training spec) as
pred_logits (1 x queries x classes) and pred_boxes (1 x queries x 4, center x, center y,
width and height, each normalized to 0-1). TAO's DINO post-processing takes a sigmoid of
each logit, keeps the top scores over every query and class, and needs no NMS, since DINO
learns not to repeat a box. That is what this does.

TAO numbers classes from 1, so a DINO model can return one more class than its labels file
lists, with an unused class 0. When that's the case, class 0 is taken as background.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .boxes import Detection


@dataclass(frozen=True)
class QueryDecoder:
    labels: tuple[str, ...]
    top_k: int = 100
    thresholds: dict[str, float] = field(default_factory=lambda: {"person": 0.5})
    default_threshold: float = 0.5

    def decode(
        self, logits: np.ndarray, boxes: np.ndarray, image_size: tuple[int, int]
    ) -> list[Detection]:
        logits = np.asarray(logits, np.float32).reshape(-1, np.shape(logits)[-1])
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        labels = self.labels
        if logits.shape[1] == len(labels) + 1 and "background" not in labels:
            labels = ("background", *labels)  # TAO's unused class 0
        if logits.shape[1] != len(labels):
            raise ValueError(
                f"the model has {logits.shape[1]} classes but {len(self.labels)} labels were given: {self.labels}"
            )
        scores = 1.0 / (1.0 + np.exp(-logits))
        flat = scores.ravel()
        k = min(self.top_k, flat.size)
        top = np.argpartition(-flat, k - 1)[:k]
        top = top[np.argsort(-flat[top], kind="stable")]
        w, h = image_size
        found = []
        for idx in top:
            q, c = divmod(int(idx), logits.shape[1])
            label = labels[c]
            score = float(flat[idx])
            if score < self.thresholds.get(label, self.default_threshold) or label in (
                "background",
                "BG",
            ):
                continue
            cx, cy, bw, bh = boxes[q]
            x1 = float(np.clip((cx - bw / 2) * w, 0, w))
            y1 = float(np.clip((cy - bh / 2) * h, 0, h))
            x2 = float(np.clip((cx + bw / 2) * w, 0, w))
            y2 = float(np.clip((cy + bh / 2) * h, 0, h))
            if x2 > x1 and y2 > y1:
                found.append(Detection(label, score, x1, y1, x2, y2))
        return found
