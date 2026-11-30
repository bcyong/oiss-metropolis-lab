"""A tiny made-up Perceive-style testcase, for tests that need one without the dataset.

Two straight-down pinhole cameras 3 m up, expressed in the dataset's own file formats
(a polynomial<8> model whose only nonzero terms are linear, and a scene pose quaternion
stored x, y, z, w), ground-truth tracks in floor-histogram cells, and short videos with a
bright square where each person is. Nothing here comes from the real dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from lab.detectors.boxes import Detection
from lab.detectors.preprocess import Preprocess
from .geometry import KK

W, H = 896, 672
FOCAL = 500.0
SCENE = "lab_scene01"
CASE = "900_lab_walk"
CAMS = {"C0000001_v1": (0.0, 2.0, 3.0), "C0000002_v1": (3.0, 2.0, 3.0)}
DOWN = [1.0, 0.0, 0.0, 0.0]  # 180 degrees about x: camera z looks down, camera y points to world -y
FRAMES = 30
FPS = 15.0
TOP_LEFT = (-2.0, -1.0)
HIST = 0.1


def pinhole_sensor(sensor_id: str) -> dict:
    a = np.zeros((2, KK))
    scale = 1 / 400.0
    a[0, KK - 3] = 1 / (FOCAL * scale)  # x term
    a[1, KK - 2] = 1 / (FOCAL * scale)  # y term
    return {
        "model": "polynomial<8>",
        "sensor-id": sensor_id,
        "format": [W, H],
        "center": [W / 2, H / 2],
        "scale": scale,
        "calib-region": [0, 0, W, H],
        "A": a.tolist(),
        "calib-hull": [[0, 0], [W, 0], [W, H], [0, H]],
    }


def tracks() -> list[dict]:
    """Two people: one walks under camera A toward B, one stands under camera B."""
    walker = [[int(round((x - TOP_LEFT[0]) / HIST)), int(round((2.0 - TOP_LEFT[1]) / HIST)), f, 0.0, -1]
              for f, x in enumerate(np.linspace(-0.5, 1.5, FRAMES))]
    stander = [[int(round((3.2 - TOP_LEFT[0]) / HIST)), int(round((2.5 - TOP_LEFT[1]) / HIST)), f, 0.0, -1] for f in range(10, FRAMES)]
    return [
        {"id": 1, "label": "UNLABELLED", "cost": 0.0, "height": 0.0, "path": walker},
        {"id": 2, "label": "UNLABELLED", "cost": 0.0, "height": 0.0, "path": stander},
    ]


def world_at(frame: int) -> list[tuple[float, float]]:
    pts = []
    for t in tracks():
        for x, y, f, *_ in t["path"]:
            if f == frame:
                pts.append((TOP_LEFT[0] + x * HIST, TOP_LEFT[1] + y * HIST))
    return pts


def pixel(cam: tuple[float, float, float], x: float, y: float, z: float) -> tuple[float, float]:
    depth = cam[2] - z
    return (W / 2 + FOCAL * (x - cam[0]) / depth, H / 2 - FOCAL * (y - cam[1]) / depth)


def write(root: Path) -> Path:
    (root / "calibration" / "scenes").mkdir(parents=True)
    (root / "calibration" / "binocular").mkdir(parents=True)
    case = root / "testcases" / CASE
    case.mkdir(parents=True)
    scene = {
        "type": "SceneDescriptionInfo",
        "scene-key": SCENE,
        "hist-aabb": [-2, -1, 5, 5],
        "global-transformation": {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": 1.0},
        "bcam-keys": list(CAMS),
        "bcam-transforms": [{"translation": list(c), "rotation": DOWN, "scale": 1.0} for c in CAMS.values()],
    }
    (root / "calibration" / "scenes" / f"{SCENE}.json").write_text(json.dumps(scene))
    for i, key in enumerate(CAMS):
        rig = {"camera-id": key.lower(), "baseline": 0.15, "sensor0": pinhole_sensor(f"STR9000{i}"), "sensor1": pinhole_sensor(f"STR9100{i}")}
        (root / "calibration" / "binocular" / f"{key}.json").write_text(json.dumps(rig))
    manifest = {
        "type": "SceneManifest",
        "scene-key": SCENE,
        "videos": [{"camera": k, "file": f"{k}.mp4", "timestamp": "1970-01-01T00:00:00.000000", "fps": FPS} for k in CAMS],
    }
    (case / "manifest.json").write_text(json.dumps(manifest))
    gt = {"track_results": {"frame-duration": 1 / FPS, "frames": FRAMES, "start-frame": 0, "hist-sz": HIST,
                            "top-left": list(TOP_LEFT), "width": 70, "height": 60, "tracks": tracks()}}
    (case / "ground-truth.json").write_text(json.dumps(gt))
    for key, cam in CAMS.items():
        out = cv2.VideoWriter(str(case / f"{key}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (2 * W, H))
        for f in range(FRAMES):
            img = np.zeros((H, 2 * W, 3), np.uint8)
            for x, y in world_at(f):
                u, v = pixel(cam, x, y, 0.9)
                if 0 <= u < W and 0 <= v < H:
                    cv2.rectangle(img, (int(u - 30), int(v - 40)), (int(u + 30), int(v + 40)), (255, 255, 255), -1)
            out.write(img)
        out.release()
    return root


class BlobSpec:
    preprocess = Preprocess()  # the shape views letterbox to, as for PeopleNet
    key = "test-blobs"
    name = "Blob finder"
    version = "0.0"
    provenance = {"name": "Blob finder", "version": "0.0"}


class BlobDetector:
    """Stands in for PeopleNet: every bright rectangle is a person, scored 0.8."""

    spec = BlobSpec()
    providers = ["CPUExecutionProvider"]

    def infer(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        dets = [Detection("person", 0.8, float(x), float(y), float(x + w), float(y + h)) for x, y, w, h, area in stats[1:n] if area > 200]
        return dets, 1.0
