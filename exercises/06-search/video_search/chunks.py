"""Split a store video into chunks, blur people where needed, and keep what search needs.

VSS splits each stream into fixed chunks and runs a VLM and CV models on each. Here a chunk is
60 seconds by default. For each one this writes the (blurred) clip, picks a few keyframes for
the captioner, and counts people with the detector: the peak and the mean over the frames it
looked at. That count is the CV metadata that answers "when was it most crowded?" without a
caption at all.

Frames that need blurring are all run through the detector. Frames that don't (rendered
SmartSpaces people) are sampled for the people count only.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .people import PeopleDetector
from .redact import Redactor
from .sources import Clip


@dataclass
class Chunk:
    clip: Clip
    index: int
    start: datetime
    end: datetime
    path: Path
    sha256: str = ""
    redacted: bool = False
    keyframes: list[bytes] = field(default_factory=list)  # JPEG bytes, already blurred if the clip needs it
    keyframe_offsets: list[float] = field(default_factory=list)  # seconds from the chunk's start
    people_peak: int = 0
    people_mean: float = 0.0
    frames: int = 0


def _resize(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def to_h264(path: Path) -> bool:
    """Re-encode an OpenCV mp4v file to H.264 so a browser can play it. Needs ffmpeg; skipped without it."""
    if not shutil.which("ffmpeg"):
        return False
    tmp = path.with_suffix(".h264.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-an", str(tmp)]
    if subprocess.run(cmd).returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(path)
    return True


def split(
    clip: Clip,
    out_dir: Path,
    name_for,
    detector: PeopleDetector | None,
    seconds: float = 60.0,
    keyframes: int = 4,
    max_width: int = 960,
    count_every: float = 0.5,
    limit_seconds: float | None = None,
    h264: bool = True,
) -> Iterator[Chunk]:
    """Yield one Chunk per `seconds` of clip, writing each clip file under out_dir.

    name_for(clip, index, start) gives the chunk's file stem (its Evidence id). A clip that needs
    blurring refuses to run without a detector, so no unblurred frame of real people is written.
    """
    if clip.redact and detector is None:
        raise ValueError(f"{clip.ref} shows real people and must be blurred, but no detector was given")
    cap = cv2.VideoCapture(str(clip.path))
    if not cap.isOpened():
        raise FileNotFoundError(f"OpenCV could not open {clip.path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    per_chunk = max(1, round(seconds * fps))
    if limit_seconds:
        total = min(total, round(limit_seconds * fps)) if total else round(limit_seconds * fps)
    count_step = max(1, round(count_every * fps))
    redactor = Redactor(hold=max(3, round(fps / 5)))
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_no = 0
    index = 0
    done = False
    while not done:
        start = clip.start + timedelta(seconds=frame_no / fps)
        stem = name_for(clip, index, start)
        path = out_dir / f"{stem}.mp4"
        writer = None
        counts: list[int] = []
        n = 0
        # keyframes evenly inside the chunk, never on its very first or last frame
        picks = {round(per_chunk * (k + 0.5) / keyframes) for k in range(keyframes)}
        chunk = Chunk(clip=clip, index=index, start=start, end=start, path=path, redacted=clip.redact)
        while n < per_chunk:
            if total and frame_no >= total:
                done = True
                break
            ok, frame = cap.read()
            if not ok:
                done = True
                break
            run_detector = detector is not None and (clip.redact or n % count_step == 0)
            boxes = detector.detect(frame) if run_detector else []
            if run_detector and n % count_step == 0:
                counts.append(sum(1 for b in boxes if b.label == "person"))
            if clip.redact:
                frame = redactor.apply(frame, redactor.update(boxes))
            small = _resize(frame, max_width)
            if writer is None:
                h, w = small.shape[:2]
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(small)
            if n in picks:
                ok_jpg, jpg = cv2.imencode(".jpg", _resize(small, 640), [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok_jpg:
                    chunk.keyframes.append(jpg.tobytes())
                    chunk.keyframe_offsets.append(round(n / fps, 1))
            n += 1
            frame_no += 1
        if writer is None:  # nothing left
            break
        writer.release()
        if not chunk.keyframes and n:  # a short last chunk: take its middle frame
            cap_k = cv2.VideoCapture(str(path))
            cap_k.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
            ok, frame = cap_k.read()
            cap_k.release()
            if ok:
                chunk.keyframes.append(cv2.imencode(".jpg", _resize(frame, 640))[1].tobytes())
                chunk.keyframe_offsets.append(round(n / 2 / fps, 1))
        if h264:
            to_h264(path)
        chunk.frames = n
        chunk.end = start + timedelta(seconds=n / fps)
        chunk.sha256 = sha256_of(path)
        chunk.people_peak = max(counts, default=0)
        chunk.people_mean = round(float(np.mean(counts)), 2) if counts else 0.0
        yield chunk
        index += 1
        if n < per_chunk:
            break
    cap.release()
