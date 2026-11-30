"""Tiny stand-ins for the exercise 5 datasets, built in a temp folder. No real footage.

- clips are a few frames of flat color with a gray "person" rectangle, written with OpenCV
- RetailAction samples carry metadata.json in the dataset's layout
- the Intel folder has clips_anno.json in its LLaVA-style layout
- PoseLift videos are pickles of COCO-17 poses, with a .npy of frame labels
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import cv2
import numpy as np

from lab.detectors.boxes import Detection


def write_clip(path: Path, frames: int = 12, size: tuple[int, int] = (160, 120), fps: float = 10.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(frames):
        f = np.full((h, w, 3), 40, np.uint8)
        f[20:100, 60 + i : 90 + i] = (200, 200, 200)  # a "person"
        f[20:40, 65 + i : 85 + i] = (0, 0, 255)  # a "face": red, with fine white detail that blurring removes
        f[22:38:3, 67 + i : 83 + i : 3] = (255, 255, 255)
        writer.write(f)
    writer.release()
    return path


def face_detector(frame: np.ndarray) -> list[Detection]:
    """Finds the red square the fixture draws, as PeopleNet would find a face."""
    ys, xs = np.nonzero((frame[:, :, 2] > 150) & (frame[:, :, 1] < 100) & (frame[:, :, 0] < 100))
    if xs.size == 0:
        return []
    return [Detection("face", 0.9, float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))]


def intel_dataset(root: Path) -> Path:
    data = root / "VideoSumForRetailData"
    annos = []
    descriptions = {
        "clip_conceal": "A shopper picks up a small box from the shelf and slips it into a jacket pocket.",
        "clip_normal": "A shopper looks at cereal, picks up a box and puts it in a basket.",
        "clip_not": "The shopper does not conceal anything and walks to the register.",
    }
    for name, text in descriptions.items():
        write_clip(data / "clips" / f"{name}.mp4")
        annos.append({"video": f"clips/{name}.mp4", "conversations": [{"from": "human", "value": "Describe."}, {"from": "gpt", "value": text}]})
    (data / "clips_anno.json").write_text(json.dumps(annos))
    return root


def _action(label: str, start: float, x: float, y: float) -> dict:
    return {"label": label, "start": start, "end": start + 0.1, "spatial": {"action_cam": {"rank0": {"x": x, "y": y}, "rank1": {"x": x, "y": y}}}}


def retailaction_dataset(root: Path) -> Path:
    samples = {
        "sample_00001": [_action("take", 0.1, 0.50, 0.40), _action("take", 0.3, 0.52, 0.41), _action("take", 0.6, 0.55, 0.38)],
        "sample_00002": [_action("take", 0.2, 0.30, 0.30)],
        "sample_00003": [_action("take", 0.2, 0.10, 0.10), _action("take", 0.4, 0.90, 0.90), _action("take", 0.6, 0.5, 0.95)],
        "sample_00004": [_action("touch", 0.2, 0.3, 0.3)],
    }
    for sid, actions in samples.items():
        folder = root / "test" / sid
        write_clip(folder / "rank0_video.mp4")
        write_clip(folder / "rank1_video.mp4")
        (folder / "metadata.json").write_text(json.dumps({"content": {"labels": {"action": actions}, "action_cam": {}}}))
    return root


def pose(shoulder_y: float = 100, hip_y: float = 200, wrist: tuple[float, float] = (120, 190), x: float = 100) -> np.ndarray:
    """A standing person facing the camera, torso 100 px; the right wrist placed where given."""
    kp = np.zeros((17, 3))
    kp[:, 2] = 0.9
    kp[0, :2] = (x, shoulder_y - 40)
    kp[5, :2], kp[6, :2] = (x - 30, shoulder_y), (x + 30, shoulder_y)
    kp[11, :2], kp[12, :2] = (x - 20, hip_y), (x + 20, hip_y)
    kp[9, :2] = (x - 35, hip_y + 20)  # left arm hangs down, away from the waist
    kp[10, :2] = wrist
    return kp


def poselift_video(root: Path, name: str, conceal: bool, n: int = 120) -> tuple[Path, Path]:
    frames = {}
    for f in range(n):
        if conceal and 30 <= f < 40:
            wrist = (230, 80)  # reaching out to a shelf, above the hips
        elif conceal and 45 <= f < 70:
            wrist = (110, 180)  # held at the waist: a pocket
        else:
            wrist = (135, 240)  # arm hanging by the side
        kp = pose(wrist=wrist)
        frames[f] = {7: [np.array([60.0, 50.0, 140.0, 280.0]), kp]}  # box as XYWH
    pkl = root / f"{name}.pkl"
    pkl.parent.mkdir(parents=True, exist_ok=True)
    pkl.write_bytes(pickle.dumps(frames))
    labels = np.zeros(n, np.int8)
    if conceal:
        labels[32:68] = 1
    npy = root / "GT" / f"{name}.npy"
    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, labels)
    return pkl, npy
