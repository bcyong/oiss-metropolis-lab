"""Read the Perceive multiview retail tracking dataset (CC BY-NC 4.0).

The dataset lives on Hugging Face as prcvlabs/multiview-retail-tracking and is fetched to
data/perceive by `python -m lab.perceive.fetch`. The parts used here:

  testcases/<name>/manifest.json      scene key and one video per stereo camera
  testcases/<name>/C<id>_v<k>.mp4     1792x672 side-by-side stereo, 15 fps
  testcases/<name>/ground-truth.json  annotated floor tracks, where a testcase has them
  calibration/scenes/<scene>.json     each camera's pose and the tracked floor area
  calibration/binocular/<cam>.json    the two sensors' distortion models and baseline

Ground-truth paths are lists of [x, y, frame, gaze, ...] where x and y are cells of a
floor histogram: world x = top_left.x + x * hist_sz, world y = top_left.y + y * hist_sz,
in meters (the multiview tracker's FloorHistogram convention).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path
from typing import Iterator

import numpy as np

from .geometry import Camera, PolynomialModel, Pose

SENSOR_SIZE = (896, 672)  # one sensor of a side-by-side frame


@dataclass(frozen=True)
class Track:
    id: int
    frames: np.ndarray  # (N,) frame numbers
    xy: np.ndarray  # (N, 2) world meters


@dataclass(frozen=True)
class GroundTruth:
    tracks: list[Track]
    fps: float
    start_frame: int
    frames: int
    bounds: tuple[float, float, float, float]  # world left, top, right, bottom

    @classmethod
    def from_json(cls, root: dict) -> "GroundTruth":
        tr = root["track_results"]
        left, top = (float(v) for v in tr["top-left"])
        hist = float(tr["hist-sz"])
        width = float(tr.get("width", 0)) * hist
        height = float(tr.get("height", 0)) * hist
        tracks = []
        for t in tr["tracks"]:
            path = [p for p in t["path"] if len(p) >= 3]
            if not path:
                continue
            arr = np.array([[p[0], p[1], p[2]] for p in path], float)
            xy = np.column_stack([left + arr[:, 0] * hist, top + arr[:, 1] * hist])
            tracks.append(Track(int(t["id"]), arr[:, 2].astype(int), xy))
        return cls(
            tracks,
            1.0 / float(tr["frame-duration"]),
            int(tr.get("start-frame", 0)),
            int(tr["frames"]),
            (left, top, left + width, top + height),
        )

    def at(self, frame: int) -> np.ndarray:
        """World positions (N, 2) of everyone tracked in this frame."""
        pts = [t.xy[t.frames == frame][0] for t in self.tracks if np.any(t.frames == frame)]
        return np.array(pts).reshape(-1, 2)


@dataclass(frozen=True)
class Scenario:
    """One testcase: a few seconds to two minutes of one site, every camera in sync."""

    root: Path  # the dataset folder, with testcases/ and calibration/
    name: str

    @property
    def folder(self) -> Path:
        return self.root / "testcases" / self.name

    @cached_property
    def manifest(self) -> dict:
        return _load(self.folder / "manifest.json")

    @property
    def scene_key(self) -> str:
        return self.manifest["scene-key"]

    @property
    def site(self) -> str:
        return self.scene_key.split("_")[0]

    @cached_property
    def scene(self) -> dict:
        scenes = self.root / "calibration" / "scenes"
        exact = scenes / f"{self.scene_key}.json"
        if exact.exists():
            return _load(exact)
        found = sorted(scenes.glob(f"{self.scene_key}*.json"))
        if not found:
            raise FileNotFoundError(f"no scene file for {self.scene_key} in {scenes}. Run: uv run python -m lab.perceive.fetch")
        return _load(found[0])

    @property
    def fps(self) -> float:
        rates = {float(v.get("fps", 15.0)) for v in self.manifest["videos"]}
        if len(rates) != 1:
            raise ValueError(f"{self.name}: cameras run at different rates {sorted(rates)}")
        return rates.pop()

    @cached_property
    def cameras(self) -> list[Camera]:
        """Sensor 0 (the left half of each frame) of every stereo camera in the manifest."""
        g = Pose.from_json(self.scene.get("global-transformation", {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1]}))
        poses = dict(zip(self.scene["bcam-keys"], self.scene["bcam-transforms"]))
        cams = []
        for video in self.manifest["videos"]:
            key = video["camera"]
            if key not in poses:
                raise ValueError(f"{self.name}: camera {key} is not in scene {self.scene_key}")
            rig = _load(self.root / "calibration" / "binocular" / f"{key}.json")
            model = PolynomialModel.from_json(rig["sensor0"])
            cams.append(Camera(key, model, Pose.from_json(poses[key]).then(g), SENSOR_SIZE))
        return cams

    def video(self, camera: str) -> Path:
        for v in self.manifest["videos"]:
            if v["camera"] == camera:
                return self.folder / v["file"]
        raise KeyError(camera)

    @cached_property
    def ground_truth(self) -> GroundTruth | None:
        path = self.folder / "ground-truth.json"
        return GroundTruth.from_json(_load(path)) if path.exists() else None

    @property
    def floor_bounds(self) -> tuple[float, float, float, float]:
        """World left, top, right, bottom of the tracked floor area, in meters."""
        aabb = self.scene.get("hist-aabb")
        if aabb:
            return tuple(float(v) for v in aabb)
        if self.ground_truth:
            return self.ground_truth.bounds
        raise ValueError(f"{self.scene_key} has no hist-aabb and {self.name} has no ground truth")

    def frames(self, stride: int = 1, limit: int | None = None) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Yield (frame number, {camera: left-half BGR image}) with every camera in step."""
        import cv2

        caps = {c.name: cv2.VideoCapture(str(self.video(c.name))) for c in self.cameras}
        try:
            for name, cap in caps.items():
                if not cap.isOpened():
                    raise FileNotFoundError(f"cannot open {self.video(name)}. Run: uv run python -m lab.perceive.fetch")
            n = 0
            frame_no = 0
            while limit is None or n < limit:
                images = {}
                for name, cap in caps.items():
                    ok, img = cap.read()
                    if not ok:
                        return
                    images[name] = img[:, : img.shape[1] // 2]
                if frame_no % stride == 0:
                    yield frame_no, images
                    n += 1
                frame_no += 1
        finally:
            for cap in caps.values():
                cap.release()


def _load(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def scenario_starts(day_start: datetime, scenarios: list[Scenario], gap_minutes: int = 5) -> list[datetime]:
    """Lay scenarios out one after another on the lab day, each starting on a whole minute
    so its 1-minute windows line up with the clock. Perceive strips recording dates."""
    starts, t = [], day_start
    for s in scenarios:
        starts.append(t)
        n = s.ground_truth.frames if s.ground_truth else 0
        length = timedelta(seconds=max(n / s.fps, 60))
        t = (t + length + timedelta(minutes=gap_minutes)).replace(second=0, microsecond=0)
    return starts
