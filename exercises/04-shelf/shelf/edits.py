"""Edits of a published photo: a second look, and two items swapped between facings.

Both start from the dataset's own photo; neither adds new footage.

  second_look  the same shelf a few minutes later as a camera would see it: a little
               brighter and re-encoded as JPEG. A read has to hold through it to be sent
  swap         each unit of facing A replaced with facing B's reference product and the
               other way round, so both facings hold the wrong item (misplaced_item)
"""

from __future__ import annotations

import cv2
import numpy as np

from .boxes import Box
from .dataset import ShelfPhoto
from .planogram import Facing


def second_look(image: np.ndarray, gain: float = 1.06, quality: int = 85) -> np.ndarray:
    brighter = cv2.convertScaleAbs(image, alpha=gain, beta=4)
    ok, buf = cv2.imencode(".jpg", brighter, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else brighter


def _units(photo: ShelfPhoto, f: Facing) -> list[Box]:
    r = f.region
    return [p for p in photo.products if r.x1 <= p.cx < r.x2 and r.y1 <= p.cy < r.y2]


def swap(image: np.ndarray, photo: ShelfPhoto, a: Facing, b: Facing) -> np.ndarray:
    if a.reference is None or b.reference is None:
        raise ValueError(f"both facings need a product to swap; {a.id if a.reference is None else b.id} is empty")
    out = image.copy()

    def patch(src: Box) -> np.ndarray:
        x1, y1, x2, y2 = src.ints()
        return image[y1:y2, x1:x2].copy()

    pa, pb = patch(a.reference), patch(b.reference)
    for target, piece in [(u, pb) for u in _units(photo, a)] + [(u, pa) for u in _units(photo, b)]:
        x1, y1, x2, y2 = target.ints()
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = cv2.resize(piece, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    return out
