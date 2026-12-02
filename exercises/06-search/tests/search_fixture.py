"""Small stand-ins for exercise 6's datasets, models and hosted APIs, made at test time.

The videos are drawn with OpenCV: a gray store floor with "shoppers", each a green body with a
checkerboard "face" on top. The checkerboard is fine detail that any real blur wipes out, so a
test can tell a blurred person from an unblurred one by looking at the pixels. BlobDetector
finds the shoppers by colour with OpenCV contours, so the blurring is driven by pixels, as it
is with PeopleNet.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

from video_search.people import Box
from video_search.sources import Clip
from video_search.stores import INTEL_CAMERA, INTEL_STORE, SMARTSPACES_STORE, START

W, H = 320, 180
BODY = (40, 200, 40)  # BGR green


def draw_frame(people: list[tuple[int, int]]) -> np.ndarray:
    frame = np.full((H, W, 3), 110, np.uint8)
    cv2.rectangle(frame, (0, 140), (W, H), (90, 90, 90), -1)  # floor band
    for x, y in people:
        cv2.rectangle(frame, (x, y), (x + 24, y + 50), BODY, -1)
        face = (np.indices((12, 12)) // 3).sum(axis=0) % 2 * 255  # checkerboard, 3-pixel squares
        frame[y - 12 : y, x + 6 : x + 18] = face[..., None].astype(np.uint8)
    return frame


def write_video(path: Path, seconds: float, fps: int, people_at) -> Path:
    """people_at(t) -> list of (x, y) top-left corners of each shopper's body at t seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(round(seconds * fps)):
        w.write(draw_frame(people_at(i / fps)))
    w.release()
    return path


def checker_energy(frame: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Mean absolute Laplacian in a box: high on the checkerboard, low once it is blurred."""
    x1, y1, x2, y2 = box
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return float(np.abs(cv2.Laplacian(gray, cv2.CV_32F)).mean())


class BlobDetector:
    """Finds the green shoppers and reports a person box (body and face) and a face box for each."""

    name = "blob-test"
    version = "0"

    def detect(self, frame: np.ndarray) -> list[Box]:
        mask = cv2.inRange(frame, np.array(BODY) - 20, np.array(BODY) + 20)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < 100:
                continue
            boxes.append(Box("person", 0.9, x, y - 12, x + w, y + h))
            boxes.append(Box("face", 0.8, x + 6, y - 12, x + 18, y))
        return boxes


class FixedCaptioner:
    """Captions by source clip, as a VLM would write them."""

    name = "fixed-test"

    def __init__(self, captions: dict[str, str]) -> None:
        self.captions = captions
        self.seen_frames: list[tuple[str, bytes]] = []  # (source, JPEG) for every frame it was sent

    def caption(self, chunk) -> str:
        self.seen_frames += [(chunk.clip.source, jpg) for jpg in chunk.keyframes]
        return self.captions.get(chunk.clip.ref, "A shopper walks through the aisle.")


# Three Intel-style clips: what the dataset's description says, and what our "VLM" says.
INTEL = {
    "clip_001.mp4": (
        "The shopper picks up a box of cereal, looks at it and puts it back on the shelf.",
        "A shopper picks up an item from the shelf, looks at it, then puts the item back on the shelf.",
    ),
    "clip_002.mp4": (
        "A customer places two items in a shopping basket and walks to the checkout.",
        "A shopper puts two items in a basket and walks toward the checkout. A man in a red jacket waits.",
    ),
    "clip_003.mp4": (
        "The person slips a small item into a jacket pocket.",
        "A shopper puts a small item into a pocket and walks away from the shelf.",
    ),
}


def make_intel(root: Path, fps: int = 10) -> Path:
    """An Intel-style dataset folder: clips/ and a LLaVA-style clips_anno.json."""
    base = root / "VideoSumForRetailData"
    anno = []
    for i, (name, (desc, _)) in enumerate(INTEL.items()):
        write_video(base / "clips" / name, 3, fps, lambda t, i=i: [(60 + 40 * i + int(10 * t), 60)])
        anno.append({"id": i, "video": f"clips/{name}", "conversations": [
            {"from": "human", "value": "<video>\nDescribe the video."}, {"from": "gpt", "value": desc}]})
    (base / "clips_anno.json").write_text(json.dumps(anno))
    return base


def intel_test_clips(base: Path) -> list[Clip]:
    from video_search.sources import intel_clips

    return intel_clips(base.parent)


def smartspaces_clip(root: Path, fps: int = 10, seconds: float = 5) -> Clip:
    """A SmartSpaces-style camera video: one shopper for the first 2 s, three after that."""
    path = write_video(
        root / "MTMC_Tracking_2024" / "train" / "scene_072" / "camera_0650" / "video.mp4",
        seconds,
        fps,
        lambda t: [(30, 70)] if t < 2 else [(30, 70), (130, 70), (230, 70)],
    )
    return Clip(SMARTSPACES_STORE, "cam-0650", path, START, "smartspaces", "scene_072/camera_0650", redact=False)


def captions() -> dict[str, str]:
    out = {name: cap for name, (_, cap) in INTEL.items()}
    out["scene_072/camera_0650"] = "Three shoppers browse the aisle; no line at the checkout."
    return out


__all__ = ["BlobDetector", "FixedCaptioner", "INTEL", "INTEL_CAMERA", "INTEL_STORE", "captions", "checker_energy",
           "draw_frame", "intel_test_clips", "make_intel", "smartspaces_clip", "timedelta", "write_video"]
