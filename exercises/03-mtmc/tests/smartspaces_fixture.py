"""A small made-up scene in the PhysicalAI-SmartSpaces 2024 layout, for tests.

Three cameras on poles around a 12 x 8 m floor, five people walking for 20 seconds at
30 FPS, and ground truth in the dataset's format. The calibration files vary on purpose:
one has a projection matrix and a homography, one has only a homography stored image to
world, and one has only a homography stored world to image, so the reader's checks run.
Videos are drawn only when asked for, with each person as a block of their own colors.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

W, H = 1920, 1080
FPS = 30
CAMERAS = {
    # id: (position, look-at point)
    101: ((-1.0, -1.0, 4.0), (6.0, 4.0, 0.0)),
    102: ((13.0, -1.0, 4.0), (6.0, 4.0, 0.0)),
    103: ((6.0, 9.5, 4.0), (6.0, 3.0, 0.0)),
}
COLORS = [((40, 40, 220), (90, 60, 30)), ((40, 200, 40), (30, 30, 30)), ((220, 120, 30), (200, 200, 200)),
          ((30, 200, 230), (120, 30, 120)), ((200, 40, 200), (40, 140, 140))]


def projection(position, target, f: float = 1100.0) -> np.ndarray:
    c = np.array(position, float)
    z = np.array(target, float) - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera axes in world coordinates (x right, y down, z forward)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    return K @ np.hstack([R, (-R @ c)[:, None]])


def walkers(frames: int = 20 * FPS) -> np.ndarray:
    """(people, frames, 2) floor positions."""
    t = np.arange(frames) / FPS
    paths = [
        np.stack([1.5 + 0.45 * t, 2.0 + 0 * t], 1),
        np.stack([10.5 - 0.4 * t, 6.0 - 0.1 * t], 1),
        np.stack([6 + 3 * np.cos(t / 4), 4 + 2.2 * np.sin(t / 4)], 1),
        np.stack([3.0 + 0 * t, 1.0 + 0.3 * t], 1),
        np.stack([9.0 + 0.05 * t, 1.5 + 0.25 * t], 1),
    ]
    return np.stack(paths)


def project(P: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    homog = np.hstack([pts, np.ones((len(pts), 1))]) @ P.T
    return homog[:, :2] / homog[:, 2:3], homog[:, 2]


def boxes(P: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """x, y, w, h of a 1.7 m tall, 0.5 m wide person standing at each floor point, or NaN when out of view."""
    foot, d1 = project(P, np.column_stack([xy, np.zeros(len(xy))]))
    head, d2 = project(P, np.column_stack([xy, np.full(len(xy), 1.7)]))
    h = foot[:, 1] - head[:, 1]
    w = 0.3 * h
    out = np.column_stack([foot[:, 0] - w / 2, head[:, 1], w, h])
    ok = (d1 > 0) & (d2 > 0) & (out[:, 0] >= 0) & (out[:, 1] >= 0) & (out[:, 0] + w <= W) & (foot[:, 1] <= H) & (h > 20)
    out[~ok] = np.nan
    return out


def build(root: Path, video_seconds: float = 0, frames: int = 20 * FPS) -> Path:
    """Write the scene under root/MTMC_Tracking_2024/val/scene_900 and return its folder."""
    scene = Path(root) / "MTMC_Tracking_2024" / "val" / "scene_900"
    scene.mkdir(parents=True, exist_ok=True)
    people = walkers(frames)
    rows = []
    for k, (cid, (pos, target)) in enumerate(CAMERAS.items()):
        P = projection(pos, target)
        Hw = P[:, [0, 1, 3]]
        Hw = Hw / Hw[2, 2]
        cam = scene / f"camera_{cid:04d}"
        cam.mkdir(exist_ok=True)
        if k == 0:
            calib = {"camera projection matrix": P.tolist(), "homography matrix": Hw.tolist()}
        elif k == 1:
            calib = {"homography matrix": np.linalg.inv(Hw).tolist()}
        else:
            calib = {"homography matrix": Hw.tolist()}
        (cam / "calibration.json").write_text(json.dumps(calib))
        all_boxes = [boxes(P, people[p]) for p in range(len(people))]
        for f in range(frames):
            for p in range(len(people)):
                b = all_boxes[p][f]
                if np.all(np.isfinite(b)):
                    x, y = people[p, f]
                    rows.append(f"{cid} {p + 1} {f} {int(b[0])} {int(b[1])} {int(b[2])} {int(b[3])} {x:.3f} {y:.3f}")
        if video_seconds:
            n = int(video_seconds * FPS)
            out = cv2.VideoWriter(str(cam / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
            for f in range(n):
                img = np.full((H, W, 3), 128, np.uint8)
                order = sorted(range(len(people)), key=lambda p: -all_boxes[p][f][3] if np.isfinite(all_boxes[p][f][3]) else 0)
                for p in reversed(order):
                    b = all_boxes[p][f]
                    if not np.all(np.isfinite(b)):
                        continue
                    x, y, w, h = map(int, b)
                    top, bottom = COLORS[p]
                    cv2.rectangle(img, (x, y), (x + w, y + h // 2), top, -1)
                    cv2.rectangle(img, (x, y + h // 2), (x + w, y + h), bottom, -1)
                out.write(img)
            out.release()
    (scene / "ground_truth.txt").write_text("\n".join(rows) + "\n")
    return scene


def true_pose(cid: int) -> tuple[tuple[float, float, float], float, float, float]:
    """position, yaw, pitch and hfov of a fixture camera, from its definition."""
    pos, target = CAMERAS[cid]
    d = np.array(target) - np.array(pos)
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    hfov = math.degrees(2 * math.atan(W / (2 * 1100.0)))
    return pos, yaw, pitch, hfov
