"""Read clips, blur people's faces, and write the redacted clip that becomes OISS Evidence.

Every frame goes through a detector (PeopleNet in practice) before it is stored or sent to
the VLM, so no unblurred face leaves the machine. Two modes:

  faces   (default) blur each face box, and the head of every person box too, since a face
          detector misses faces turned away or small. Hands, items and bags stay sharp, which
          is what the VLM and a reviewer need to see.
  people  blur every person box whole.

Both are recorded as redaction people_blurred in OISS, the closest term OISS has.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from lab.detectors.boxes import Detection

Detector = Callable[[np.ndarray], list[Detection]]  # a frame in, boxes in its own pixels out


@dataclass
class Clip:
    frames: list[np.ndarray]  # BGR
    fps: float

    @property
    def seconds(self) -> float:
        return len(self.frames) / self.fps if self.fps else 0.0


def read_clip(path: Path, max_frames: int = 900) -> Clip:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"can't open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise OSError(f"no frames in {path}")
    return Clip(frames, float(fps))


def head_box(person: Detection) -> Detection:
    """The top of a person box, where the head is in a standing view and most of a top view."""
    w, h = person.x2 - person.x1, person.y2 - person.y1
    side = min(w, h) * 0.55
    cx = (person.x1 + person.x2) / 2
    return Detection("face", person.score, cx - side / 1.6, person.y1, cx + side / 1.6, person.y1 + max(side, 0.22 * h))


def regions(boxes: Iterable[Detection], mode: str = "faces") -> list[Detection]:
    boxes = list(boxes)
    if mode == "people":
        return [b for b in boxes if b.label in ("person", "face")]
    return [b for b in boxes if b.label == "face"] + [head_box(b) for b in boxes if b.label == "person"]


def blur(frame: np.ndarray, areas: Iterable[Detection], pad: float = 0.15) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    for b in areas:
        px, py = (b.x2 - b.x1) * pad, (b.y2 - b.y1) * pad
        x1, y1 = max(0, int(b.x1 - px)), max(0, int(b.y1 - py))
        x2, y2 = min(w, int(b.x2 + px) + 1), min(h, int(b.y2 + py) + 1)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        # Pixelate to about 8x8 cells, then blur hard: a light Gaussian blur on a small face can be partly undone.
        small = cv2.resize(roi, (max(1, min(8, x2 - x1)), max(1, min(8, y2 - y1))), interpolation=cv2.INTER_AREA)
        k = max(3, (min(x2 - x1, y2 - y1) // 2) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR), (k, k), 0)
    return out


def redact(clip: Clip, detector: Detector, mode: str = "faces") -> tuple[Clip, int]:
    """The blurred clip, and how many regions were blurred in all."""
    frames, count = [], 0
    for f in clip.frames:
        areas = regions(detector(f), mode)
        count += len(areas)
        frames.append(blur(f, areas))
    return Clip(frames, clip.fps), count


def write_clip(clip: Clip, path: Path) -> str:
    """Write an MP4 (H.264 when ffmpeg is installed, so browsers play it) and return its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = clip.frames[0].shape[:2]
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.mp4"
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), clip.fps, (w, h))
        for f in clip.frames:
            writer.write(f)
        writer.release()
        ffmpeg = shutil.which("ffmpeg")
        done = False
        if ffmpeg:
            cmd = [ffmpeg, "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(path)]
            done = subprocess.run(cmd, capture_output=True).returncode == 0
        if not done:
            shutil.copyfile(raw, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(clip: Clip, n: int = 8) -> list[tuple[int, np.ndarray]]:
    """n frames spread evenly over the clip, as (index, frame)."""
    if len(clip.frames) <= n:
        return list(enumerate(clip.frames))
    idx = np.linspace(0, len(clip.frames) - 1, n).round().astype(int)
    return [(int(i), clip.frames[i]) for i in idx]
