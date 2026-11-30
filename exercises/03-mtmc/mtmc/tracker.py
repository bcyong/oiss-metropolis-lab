"""A per-camera tracker: a constant-velocity Kalman filter per person and Hungarian matching
on box overlap, in the style of SORT.

This is the job DeepStream's tracker plugin (NvDCF, IOU or NvSORT) does inside one camera
before anything crosses cameras. Its output is tracklets: one camera's unbroken view of
one person, which the multi-camera step then joins up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of Nx4 and Mx4 boxes given as x, y, w, h."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


class _Kalman:
    """State [cx, cy, w, h, vcx, vcy, vw, vh], measured [cx, cy, w, h], one step per frame."""

    def __init__(self, box: np.ndarray) -> None:
        x, y, w, h = box
        self.x = np.array([x + w / 2, y + h / 2, w, h, 0, 0, 0, 0], dtype=float)
        self.P = np.diag([10, 10, 10, 10, 1e3, 1e3, 1e3, 1e3]).astype(float)
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.Hm = np.eye(4, 8)
        self.Q = np.diag([1, 1, 1, 1, 0.05, 0.05, 0.05, 0.05]).astype(float)
        self.R = np.diag([4, 4, 16, 16]).astype(float)

    def predict(self, steps: int = 1) -> np.ndarray:
        for _ in range(max(1, steps)):
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.T + self.Q
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        return self.box()

    def update(self, box: np.ndarray) -> None:
        x, y, w, h = box
        z = np.array([x + w / 2, y + h / 2, w, h])
        S = self.Hm @ self.P @ self.Hm.T + self.R
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.Hm @ self.x)
        self.P = (np.eye(8) - K @ self.Hm) @ self.P

    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, w, h])


@dataclass
class Tracklet:
    camera: int
    id: int
    frames: list[int] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.frames, dtype=int), np.asarray(self.boxes, dtype=float).reshape(-1, 4)

    @property
    def start(self) -> int:
        return self.frames[0]

    @property
    def end(self) -> int:
        return self.frames[-1]


@dataclass
class _Live:
    kf: _Kalman
    tracklet: Tracklet
    last: int
    hits: int = 1


def track(camera: int, detections: dict[int, np.ndarray], iou_gate: float = 0.3, max_age: int = 15,
          min_hits: int = 3, min_length: int = 10) -> list[Tracklet]:
    """Track one camera's boxes. Frames may be strided; max_age counts in frames of video."""
    live: list[_Live] = []
    done: list[Tracklet] = []
    next_id = 1
    prev = None
    for frame in sorted(detections):
        dets = detections[frame]
        steps = 1 if prev is None else frame - prev
        prev = frame
        predicted = np.array([t.kf.predict(steps) for t in live]).reshape(-1, 4)
        matches: list[tuple[int, int]] = []
        if len(live) and len(dets):
            overlap = iou(predicted, dets[:, :4])
            rows, cols = linear_sum_assignment(-overlap)
            matches = [(r, c) for r, c in zip(rows, cols) if overlap[r, c] >= iou_gate]
        matched_t = {r for r, _ in matches}
        matched_d = {c for _, c in matches}
        for r, c in matches:
            t = live[r]
            t.kf.update(dets[c, :4])
            t.tracklet.frames.append(frame)
            t.tracklet.boxes.append(dets[c, :4].copy())
            t.tracklet.scores.append(float(dets[c, 4]))
            t.last, t.hits = frame, t.hits + 1
        for c in range(len(dets)):
            if c not in matched_d:
                tl = Tracklet(camera, next_id, [frame], [dets[c, :4].copy()], [float(dets[c, 4])])
                next_id += 1
                live.append(_Live(_Kalman(dets[c, :4]), tl, frame))
        keep = []
        for i, t in enumerate(live):
            if i not in matched_t and frame - t.last > max_age:
                if t.hits >= min_hits:
                    done.append(t.tracklet)
            else:
                keep.append(t)
        live = keep
    done += [t.tracklet for t in live if t.hits >= min_hits]
    out = [t for t in done if len(t.frames) >= min_length]
    out.sort(key=lambda t: (t.start, t.id))
    return out
