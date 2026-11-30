"""A top-down picture of the floor plan: cameras with their field of view, and each fused
track in its own color. Thin gray lines are the ground truth, when the scene has it.

The colors and numbers are only for this picture on your own disk. What goes to OISS is
the rotating, salted path ids.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def color(n: int) -> tuple[int, int, int]:
    """A stable, distinct BGR color for id n (golden-angle hues)."""
    hue = int((n * 137.508) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 200, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def floor_plan(result, path: Path, max_px: int = 1600, truth: bool = True) -> Path:
    floor = result.floor
    scale = min(60.0, max_px / max(floor.width, floor.depth))
    W, H = int(floor.width * scale) + 1, int(floor.depth * scale) + 1
    img = np.full((H, W, 3), 250, np.uint8)

    def px(xy: np.ndarray) -> np.ndarray:
        p = floor.to_plan(xy)
        return np.stack([p[:, 0] * scale, (floor.depth - p[:, 1]) * scale], axis=1).round().astype(np.int32)

    for x in range(0, int(floor.width) + 1):
        cv2.line(img, (int(x * scale), 0), (int(x * scale), H), (235, 235, 235), 1)
    for y in range(0, int(floor.depth) + 1):
        cv2.line(img, (0, int(H - y * scale)), (W, int(H - y * scale)), (235, 235, 235), 1)

    if truth and result.scene.truth is not None:
        gt = result.scene.truth
        lo, hi = result.frame_range
        gt = gt[(gt[:, 2] >= lo) & (gt[:, 2] < hi)]
        for pid in np.unique(gt[:, 1]):
            rows = gt[gt[:, 1] == pid]
            rows = rows[np.argsort(rows[:, 2])]
            _, first = np.unique(rows[:, 2], return_index=True)
            pts = px(rows[first][:: max(1, len(first) // 400), 7:9])
            cv2.polylines(img, [pts], False, (200, 200, 200), 1, cv2.LINE_AA)

    for c in result.scene.cameras:
        cx, cy = px(np.array(c.pose.position[:2]))[0]
        r = 3.0 * scale
        a0, a1 = math.radians(c.pose.yaw - c.pose.hfov / 2), math.radians(c.pose.yaw + c.pose.hfov / 2)
        wedge = np.array([[cx, cy], [cx + r * math.cos(a0), cy - r * math.sin(a0)], [cx + r * math.cos(a1), cy - r * math.sin(a1)]], np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [wedge], (255, 220, 180))
        img = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)
        cv2.circle(img, (int(cx), int(cy)), 6, (120, 60, 20), -1, cv2.LINE_AA)
        tx = int(cx) + 8 if cx < W - 90 else int(cx) - 80
        cv2.putText(img, c.oiss_id, (tx, int(cy) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 60, 20), 1, cv2.LINE_AA)

    for t in result.tracks:
        pts = px(t.xy[:: max(1, len(t.xy) // 600)])
        col = color(t.id)
        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in pts[-1]), 4, col, -1, cv2.LINE_AA)
        cv2.putText(img, str(t.id), (int(pts[0][0]) + 4, int(pts[0][1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

    caption = f"{result.scene.name}: {len(result.tracks)} people across {len(result.scene.cameras)} cameras"
    if result.after is not None:
        caption += f", HOTA {100 * result.after.hota:.1f}"
    cv2.putText(img, caption, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path
