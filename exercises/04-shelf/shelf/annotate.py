"""Draw a compliance view of one shelf photo: each facing outlined in its status color,
detected products as thin boxes, and the facing's fill level and any flag on its tag."""

from __future__ import annotations

import cv2
import numpy as np

from .compliance import Read
from .planogram import Fixture

# BGR
COLORS = {
    "in_stock": (90, 200, 60),
    "low_stock": (20, 170, 255),
    "out_of_stock": (60, 60, 230),
    "unknown": (160, 160, 160),
    "misplaced": (200, 80, 200),
    "held": (160, 160, 160),
}


def color_for(read: Read | None) -> tuple[int, int, int]:
    if read is None:
        return COLORS["held"]
    if "misplaced_item" in read.flags:
        return COLORS["misplaced"]
    return COLORS[read.status]


def draw(image: np.ndarray, fixture: Fixture, reads: list[Read], held: list[str] = ()) -> np.ndarray:
    out = image.copy()
    scale = max(1.0, max(image.shape[:2]) / 1600)
    by_id = {r.facing: r for r in reads}
    for f in fixture.facings:
        r = by_id.get(f.id)
        c = color_for(r)
        x1, y1, x2, y2 = f.region.ints()
        for u in r.unit_boxes if r else []:
            a = u.ints()
            cv2.rectangle(out, a[:2], a[2:], c, max(1, int(scale)))
        overlay = out.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), c, -1)
        out = cv2.addWeighted(overlay, 0.12, out, 0.88, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, max(2, int(2 * scale)))
        if r is None:
            text = "held"
        else:
            text = f"{int(r.fill * 100)}%" + (" misplaced" if "misplaced_item" in r.flags else "")
        tx1, ty1 = f.tag.ints()[:2]
        cv2.putText(out, text, (tx1, max(12, ty1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (0, 0, 0), int(3 * scale), cv2.LINE_AA)
        cv2.putText(out, text, (tx1, max(12, ty1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, c, max(1, int(scale)), cv2.LINE_AA)
    return out
