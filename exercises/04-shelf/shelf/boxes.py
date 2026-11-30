"""Boxes on a shelf photo, and how to score one set of boxes against another.

Boxes are in pixels, (x1, y1) top left and (x2, y2) bottom right, as every dataset and
detector here is converted to.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import numpy as np

PRODUCT = "product"
PRICE = "price_tag"
EMPTY = "empty_shelf"


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = PRODUCT
    score: float = 1.0

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    def clip(self, width: int, height: int) -> "Box":
        return replace(
            self,
            x1=min(max(self.x1, 0.0), width),
            y1=min(max(self.y1, 0.0), height),
            x2=min(max(self.x2, 0.0), width),
            y2=min(max(self.y2, 0.0), height),
        )

    def ints(self) -> tuple[int, int, int, int]:
        return int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2))


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: Sequence[Box], threshold: float = 0.5) -> list[Box]:
    """Greedy non-maximum suppression within each label."""
    kept: list[Box] = []
    for b in sorted(boxes, key=lambda b: -b.score):
        if all(k.label != b.label or iou(k, b) < threshold for k in kept):
            kept.append(b)
    return kept


def match(found: Sequence[Box], truth: Sequence[Box], threshold: float = 0.5) -> tuple[int, int, int]:
    """Greedy one-to-one matching by IoU, best score first. Returns (true pos, false pos, false neg)."""
    used = [False] * len(truth)
    tp = 0
    for f in sorted(found, key=lambda b: -b.score):
        best, best_iou = -1, threshold
        for i, t in enumerate(truth):
            if not used[i]:
                v = iou(f, t)
                if v >= best_iou:
                    best, best_iou = i, v
        if best >= 0:
            used[best] = True
            tp += 1
    return tp, len(found) - tp, len(truth) - tp


def score(pairs: Iterable[tuple[Sequence[Box], Sequence[Box]]], threshold: float = 0.5) -> dict[str, float]:
    """Precision, recall and F1 at an IoU threshold over (found, truth) pairs, one pair per photo."""
    tp = fp = fn = 0
    for found, truth in pairs:
        a, b, c = match(found, truth, threshold)
        tp, fp, fn = tp + a, fp + b, fn + c
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn}


def median_width(boxes: Sequence[Box]) -> float:
    return float(np.median([b.w for b in boxes])) if boxes else 0.0
