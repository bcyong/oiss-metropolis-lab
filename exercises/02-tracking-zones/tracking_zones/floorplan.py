"""Top-down pictures of the lab store: the occupancy heatmap and the plan for drawing zones.

OISS has no heatmap record, and ZoneMetric can't carry one shopper, so the heatmap is
only an image (and a Foxglove Grid in the MCAP recording) that stays on your disk. It is
the picture the Metropolis Occupancy Heatmap workflow draws: seconds of presence per
floor cell, here 25 cm square, summed over the run.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .zones import StoreZones

PX_PER_M = 60
MARGIN = 40
TOP = 30  # extra room above the plan for the title


def occupancy_grid(xy: np.ndarray, present: np.ndarray, width: float, depth: float, seconds_per_frame: float, cell: float = 0.25) -> np.ndarray:
    """Seconds of presence per cell, (rows, cols) with row 0 at y = 0 (south)."""
    cols, rows = max(1, int(np.ceil(width / cell))), max(1, int(np.ceil(depth / cell)))
    grid = np.zeros((rows, cols))
    pts = xy[present]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts):
        c = np.clip((pts[:, 0] / cell).astype(int), 0, cols - 1)
        r = np.clip((pts[:, 1] / cell).astype(int), 0, rows - 1)
        np.add.at(grid, (r, c), seconds_per_frame)
    return grid


class Canvas:
    """A floor-plan image: meters to pixels with north up."""

    def __init__(self, width: float, depth: float) -> None:
        self.width, self.depth = width, depth
        self.img = np.full((int(depth * PX_PER_M) + 2 * MARGIN + TOP, max(int(width * PX_PER_M) + 2 * MARGIN, 480), 3), 245, np.uint8)

    def px(self, x: float, y: float) -> tuple[int, int]:
        return int(round(MARGIN + x * PX_PER_M)), int(round(MARGIN + TOP + (self.depth - y) * PX_PER_M))

    def heat(self, grid: np.ndarray) -> None:
        if grid.max() <= 0:
            return
        norm = np.sqrt(grid / grid.max())  # square root so quiet cells still show
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        color = cv2.flip(color, 0)  # row 0 is south; images draw north at the top
        w, h = int(self.width * PX_PER_M), int(self.depth * PX_PER_M)
        color = cv2.resize(color, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(cv2.flip((grid > 0).astype(np.uint8), 0), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        region = self.img[MARGIN + TOP : MARGIN + TOP + h, MARGIN : MARGIN + w]
        region[mask] = color[mask]

    def grid_lines(self) -> None:
        for x in range(int(self.width) + 1):
            cv2.line(self.img, self.px(x, 0), self.px(x, self.depth), (215, 215, 215), 1)
            cv2.putText(self.img, f"{x}", (self.px(x, 0)[0] - 4, self.px(x, 0)[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
        for y in range(int(self.depth) + 1):
            cv2.line(self.img, self.px(0, y), self.px(self.width, y), (215, 215, 215), 1)
            cv2.putText(self.img, f"{y}", (self.px(0, y)[0] - 22, self.px(0, y)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
        cv2.rectangle(self.img, self.px(0, self.depth), self.px(self.width, 0), (60, 60, 60), 1)
        nx, ny = self.px(self.width, self.depth)
        cv2.arrowedLine(self.img, (nx + 18, ny + 30), (nx + 18, ny + 4), (60, 60, 60), 2, tipLength=0.35)
        cv2.putText(self.img, "N", (nx + 12, ny + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)

    def zones(self, zones: StoreZones) -> None:
        for z in zones.zones:
            pts = np.array([self.px(p["x"], p["y"]) for p in z["polygon"]], np.int32)
            cv2.polylines(self.img, [pts], True, (200, 120, 30), 2)
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(self.img, z["id"], (int(cx) - 30, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 120, 30), 1)
        for q in zones.queues:
            if q.service:
                pts = np.array([self.px(x, y) for x, y in q.service], np.int32)
                cv2.polylines(self.img, [pts], True, (40, 160, 230), 2)
        for ln in zones.lines:
            cv2.arrowedLine(self.img, self.px(*ln.a), self.px(*ln.b), (40, 40, 220), 3, tipLength=0.08)

    def cameras(self, cameras: list[dict]) -> None:
        for c in cameras:
            x, y = c["position"]["x"], c["position"]["y"]
            cv2.drawMarker(self.img, self.px(x, y), (30, 30, 30), cv2.MARKER_TRIANGLE_UP, 14, 2)
            cv2.putText(self.img, c["id"], (self.px(x, y)[0] + 8, self.px(x, y)[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (30, 30, 30), 1)

    def dots(self, xy: np.ndarray, color: tuple[int, int, int], radius: int = 4) -> None:
        for x, y in np.atleast_2d(xy):
            if np.isfinite(x) and np.isfinite(y):
                cv2.circle(self.img, self.px(x, y), radius, color, -1)

    def title(self, text: str) -> None:
        cv2.putText(self.img, text, (MARGIN, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.img)
        return path


def heatmap_image(grid: np.ndarray, width: float, depth: float, zones: StoreZones, cameras: list[dict], title: str) -> Canvas:
    c = Canvas(width, depth)
    c.heat(grid)
    c.grid_lines()
    c.zones(zones)
    c.cameras(cameras)
    c.title(title)
    return c


def plan_image(width: float, depth: float, zones: StoreZones, cameras: list[dict], paths_xy: list[np.ndarray], title: str) -> Canvas:
    """Where shoppers walk (gray), where tracks begin (green) and end (red): doorways show
    up as clusters of green and red at the edge of the tracked area."""
    c = Canvas(width, depth)
    c.grid_lines()
    for xy in paths_xy:
        pts = np.array([c.px(x, y) for x, y in xy if np.isfinite(x) and np.isfinite(y)], np.int32)
        if len(pts) > 1:
            cv2.polylines(c.img, [pts], False, (170, 170, 170), 1)
    for xy in paths_xy:
        if len(xy):
            c.dots(xy[:1], (60, 170, 60), 5)
            c.dots(xy[-1:], (60, 60, 210), 5)
    c.zones(zones)
    c.cameras(cameras)
    c.title(title)
    return c
