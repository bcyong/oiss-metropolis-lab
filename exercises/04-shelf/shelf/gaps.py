"""Find gaps in a shelf: runs of empty space between products on the same shelf row.

Works from product boxes alone, so it runs on SKU-110K, which has no planogram or price
tags. Boxes are grouped into rows by their vertical centers; within a row, a horizontal
space wider than `factor` times the row's median product width is a gap. The same finder
runs on a detector's boxes and on the dataset's boxes, and the second is the reference the
first is scored against.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .boxes import EMPTY, PRODUCT, Box, iou


def rows(products: Sequence[Box]) -> list[list[Box]]:
    if not products:
        return []
    tol = 0.5 * float(np.median([p.h for p in products]))
    out: list[list[Box]] = []
    for p in sorted(products, key=lambda p: p.cy):
        if out and abs(p.cy - np.mean([q.cy for q in out[-1]])) <= tol:
            out[-1].append(p)
        else:
            out.append([p])
    return [sorted(r, key=lambda p: p.x1) for r in out if len(r) >= 3]


def find(products: Sequence[Box], factor: float = 1.0) -> list[Box]:
    gaps = []
    for row in rows([p for p in products if p.label == PRODUCT]):
        unit = float(np.median([p.w for p in row]))
        top = float(np.median([p.y1 for p in row]))
        bottom = float(np.median([p.y2 for p in row]))
        right = row[0].x2
        for p in row[1:]:
            if p.x1 - right > factor * unit:
                gaps.append(Box(right, top, p.x1, bottom, EMPTY))
            right = max(right, p.x2)
    return gaps


def compare(found: Sequence[Box], truth: Sequence[Box], threshold: float = 0.3) -> tuple[int, int, int]:
    used = [False] * len(truth)
    tp = 0
    for f in found:
        for i, t in enumerate(truth):
            if not used[i] and iou(f, t) >= threshold:
                used[i] = True
                tp += 1
                break
    return tp, len(found) - tp, len(truth) - tp
