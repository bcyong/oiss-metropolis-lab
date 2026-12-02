"""Read one scene of NVIDIA PhysicalAI-SmartSpaces, 2024 subset (the AI City Challenge 2024
multi-camera people tracking set).

On disk, as exercises/03-mtmc/fetch/smartspaces.py leaves it:

  data/smartspaces/MTMC_Tracking_2024/<split>/<scene>/
    ground_truth.txt              camera_id obj_id frame_id xmin ymin width height xworld yworld
    camera_0264/video.mp4         1080p, 30 FPS
    camera_0264/calibration.json

Frames count from 0. xworld and yworld are the person's floor position in meters, the
same in every camera that sees them, which is what makes the set a multi-camera tracking
benchmark. Camera ids in ground_truth.txt are the folder numbers (camera_0264 is 264).

The calibration file's keys differ between releases, so the reader looks for a 3x3
homography and a 3x4 projection matrix by shape and name, says which it used, and checks
which way the homography maps against the ground truth before trusting it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import Pose, apply_homography, floor_homography, foot_points, ground_footprint, pose_from_homography, pose_from_projection

FPS = 30.0
SIZE = (1920, 1080)
GT_COLUMNS = ("camera", "id", "frame", "x", "y", "w", "h", "xw", "yw")
_CAMERA_DIR = re.compile(r"^camera_(\d+)$")


@dataclass
class Camera:
    id: int
    name: str
    folder: Path
    H: np.ndarray  # world (meters, z = 0) to image pixels
    P: np.ndarray | None
    pose: Pose
    calibration_note: str
    residual_m: float | None = None  # median floor error of GT foot points, if checked

    @property
    def video(self) -> Path:
        return self.folder / "video.mp4"

    @property
    def oiss_id(self) -> str:
        return f"cam-{self.id:04d}"

    def to_floor(self, boxes: np.ndarray) -> np.ndarray:
        """World floor points (meters) of Nx4 boxes' foot points."""
        return apply_homography(np.linalg.inv(self.H), foot_points(boxes))

    def footprint(self) -> np.ndarray:
        return ground_footprint(self.H, SIZE)


@dataclass
class Scene:
    name: str
    split: str
    folder: Path
    cameras: list[Camera]
    truth: np.ndarray | None = None  # rows of GT_COLUMNS, only for the cameras loaded
    fps: float = FPS
    notes: list[str] = field(default_factory=list)

    def camera(self, cid: int) -> Camera:
        for c in self.cameras:
            if c.id == cid:
                return c
        raise KeyError(cid)

    @property
    def frames(self) -> int:
        return int(self.truth[:, 2].max()) + 1 if self.truth is not None and len(self.truth) else 0


def read_truth(path: Path, cameras: set[int] | None = None) -> np.ndarray:
    """ground_truth.txt as an (N, 9) float array. np.fromfile parses the 78 MB files quickly."""
    values = np.fromfile(path, sep=" ")
    if values.size % 9:
        raise ValueError(f"{path} does not have 9 space-separated columns per line")
    rows = values.reshape(-1, 9)
    if cameras is not None:
        rows = rows[np.isin(rows[:, 0].astype(int), sorted(cameras))]
    return rows


def _matrices(obj: Any, prefix: str = "") -> list[tuple[str, np.ndarray]]:
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found += _matrices(v, f"{prefix}{k}")
    elif isinstance(obj, list):
        try:
            arr = np.asarray(obj, dtype=float)
        except (TypeError, ValueError):
            arr = None
        if arr is not None and arr.ndim == 2 and arr.shape in ((3, 3), (3, 4)):
            found.append((prefix, arr))
        elif arr is not None and arr.ndim == 1 and arr.size in (9, 12):
            found.append((prefix, arr.reshape(3, -1)))
    return found


def read_calibration(path: Path) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
    """Find the ground homography and projection matrix in a calibration file.

    Returns (H, P, keys): H as stored (direction not yet known), P if present, and every
    matrix-shaped key seen, for the scene report."""
    data = json.loads(path.read_text())
    mats = _matrices(data)
    keys = [f"{k} {m.shape[0]}x{m.shape[1]}" for k, m in mats]
    H = next((m for k, m in mats if m.shape == (3, 3) and "homograph" in k.lower()), None)
    P = next((m for k, m in mats if m.shape == (3, 4) and "projection" in k.lower()), None)
    if P is None:
        P = next((m for k, m in mats if m.shape == (3, 4) and "extrinsic" not in k.lower()), None)
    return H, P, keys


def _residual(H_world_to_image: np.ndarray, rows: np.ndarray) -> float:
    if not len(rows):
        return float("nan")
    world = apply_homography(np.linalg.inv(H_world_to_image), foot_points(rows[:, 3:7]))
    err = np.linalg.norm(world - rows[:, 7:9], axis=1)
    return float(np.nanmedian(err))


def load_scene(folder: Path, cameras: list[int] | None = None, truth: bool = True) -> Scene:
    """Load a scene folder. cameras picks camera ids (default: every camera folder present)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found. Fetch it with exercises/03-mtmc/fetch/smartspaces.py first.")
    present = sorted(
        (int(m.group(1)), d) for d in folder.iterdir() if d.is_dir() and (m := _CAMERA_DIR.match(d.name))
    )
    if cameras:
        missing = set(cameras) - {cid for cid, _ in present}
        if missing:
            raise FileNotFoundError(f"cameras {sorted(missing)} are not in {folder}")
        present = [(cid, d) for cid, d in present if cid in cameras]
    if not present:
        raise FileNotFoundError(f"no camera_NNNN folders in {folder}")

    gt_path = folder / "ground_truth.txt"
    gt = read_truth(gt_path, {cid for cid, _ in present}) if truth and gt_path.exists() else None
    notes = []
    if gt is None:
        notes.append("no ground_truth.txt: homography direction assumed world to image, and no score")

    cams = []
    for cid, d in present:
        H, P, keys = read_calibration(d / "calibration.json")
        # In order of preference when two fit equally well: the stored homography, then the one from P.
        candidates: list[tuple[str, np.ndarray]] = []
        if H is not None:
            candidates += [("homography, world to image", H), ("homography, image to world", np.linalg.inv(H))]
        if P is not None:
            candidates.append(("projection matrix", floor_homography(P)))
        if not candidates:
            raise ValueError(f"{d / 'calibration.json'} has no 3x3 homography or 3x4 projection matrix; keys: {keys}")
        residual = None
        if gt is not None:
            rows = gt[gt[:, 0] == cid]
            rows = rows[:: max(1, len(rows) // 2000)]
            # Compared to 0.1 mm, so rounding noise, which differs between CPUs and math libraries,
            # can't pick between two that fit equally well; then the order above decides.
            scored = sorted(
                ((_residual(Hc, rows), i, name, Hc) for i, (name, Hc) in enumerate(candidates)),
                key=lambda t: (round(t[0], 4), t[1]),
            )
            residual, _, chosen, Hw = scored[0]
        else:  # without truth to score them, P is the one whose direction is known
            chosen, Hw = candidates[-1] if P is not None else candidates[0]
        pose = pose_from_projection(P, SIZE) if P is not None else pose_from_homography(Hw, SIZE)
        note = f"{chosen} (keys: {', '.join(keys)})"
        cams.append(Camera(cid, d.name, d, Hw, P, pose, note, residual))
    return Scene(folder.name, folder.parent.name, folder, cams, gt, notes=notes)
