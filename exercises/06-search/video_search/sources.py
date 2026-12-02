"""Find the source videos for exercise 6 in the two public datasets.

PhysicalAI-SmartSpaces (NVIDIA, CC BY 4.0): rendered multi-camera retail scenes. One MP4 per
camera, about 13 minutes at 1080p and 30 fps, under
    MTMC_Tracking_2024/<split>/<scene>/<camera>/video.mp4
The people in it are rendered, so its chunks need no blurring.

Video Summarization for Retail (Intel, CC BY-SA 4.0): short real clips of shoppers, each with
one text description, in VideoSumForRetailData/clips/ and clips_anno.json. The clips are not
anonymized, so every frame is blurred before it is stored or sent to a hosted model.

Neither dataset has wall-clock times, so the lab puts each on its lab day from 9:00 AM Pacific.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .stores import INTEL_CAMERA, INTEL_STORE, SMARTSPACES_STORE, START

ROOT = Path(__file__).resolve().parents[3]
SMARTSPACES_DIR = ROOT / "data" / "smartspaces"
INTEL_DIR = ROOT / "data" / "intel-retail"


@dataclass(frozen=True)
class Clip:
    """One source video and where it sits on the lab day."""

    store: str
    camera: str
    path: Path
    start: datetime  # lab-day time of the video's first frame
    source: str  # smartspaces or intel
    ref: str  # where it came from in the dataset, such as scene_072/camera_0650
    redact: bool  # real people in it, so blur before anything is stored
    description: str | None = None  # the dataset's own text, if it has one


def camera_id(folder_name: str) -> str:
    """SmartSpaces camera_0650 -> cam-0650, an OISS id for the lab's StoreLayout."""
    m = re.search(r"(\d+)$", folder_name)
    return f"cam-{m.group(1)}" if m else folder_name


def smartspaces_clips(scene: str, cameras: list[str] | None = None, root: Path = SMARTSPACES_DIR) -> list[Clip]:
    """The cameras of one SmartSpaces scene. All cameras in a scene are in sync, so each starts at 9:00."""
    videos = sorted(root.glob(f"MTMC_Tracking_2024/*/{scene}/*/video.mp4"))
    if cameras:
        wanted = set(cameras)
        videos = [v for v in videos if v.parent.name in wanted or camera_id(v.parent.name) in wanted]
    if not videos:
        raise FileNotFoundError(
            f"no videos for {scene} under {root}. Run: uv run python exercises/06-search/fetch/smartspaces.py --scene {scene}"
        )
    return [
        Clip(
            store=SMARTSPACES_STORE,
            camera=camera_id(v.parent.name),
            path=v,
            start=START,
            source="smartspaces",
            ref=f"{scene}/{v.parent.name}",
            redact=False,
        )
        for v in videos
    ]


# Keys that name the video or hold its text, across the shapes annotation files usually take.
_VIDEO_KEYS = ("video", "clip", "clip_name", "file", "filename", "file_name", "path", "name", "id", "video_id")
_TEXT_KEYS = ("description", "caption", "text", "summary", "annotation", "label", "answer")


def _text_of(value) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list):  # a list of strings, or LLaVA-style conversation turns
        texts = [_text_of(v) for v in value]
        answers = [
            _text_of(v.get("value") or v.get("content"))
            for v in value
            if isinstance(v, dict) and str(v.get("from", v.get("role", ""))).lower() in ("gpt", "assistant")
        ]
        found = [t for t in (answers or texts) if t]
        return found[-1] if found else None
    if isinstance(value, dict):
        for key in _TEXT_KEYS + ("conversations", "messages"):
            if key in value and (t := _text_of(value[key])):
                return t
    return None


def read_annotations(path: Path) -> list[tuple[str, str]]:
    """(video name, description) pairs from an annotation file, whichever common shape it takes:
    {name: text}, {name: {description: ...}}, or a list of objects naming the video and its text."""
    anno = json.loads(path.read_text())
    pairs: list[tuple[str, str]] = []
    if isinstance(anno, dict):
        items = anno.get("annotations") or anno.get("data") or anno
        if isinstance(items, dict):
            for name, value in items.items():
                if t := _text_of(value):
                    pairs.append((str(name), t))
            return pairs
        anno = items
    for entry in anno if isinstance(anno, list) else []:
        if not isinstance(entry, dict):
            continue
        name = next((str(entry[k]) for k in _VIDEO_KEYS if k in entry), None)
        if name and (t := _text_of(entry)):
            pairs.append((name, t))
    return pairs


def _resolve(name: str, clips_dir: Path, by_stem: dict[str, Path]) -> Path | None:
    direct = clips_dir / name
    if direct.is_file():
        return direct
    if (clips_dir / f"{name}.mp4").is_file():
        return clips_dir / f"{name}.mp4"
    return by_stem.get(Path(name).stem)


def intel_clips(root: Path = INTEL_DIR, limit: int | None = None, gap: float = 5.0) -> list[Clip]:
    """The Intel clips with their descriptions, one after another on the lab day with a short gap."""
    import cv2

    annos = sorted(root.rglob("clips_anno.json"))
    if not annos:
        raise FileNotFoundError(f"no clips_anno.json under {root}. Run: uv run python exercises/06-search/fetch/intel_retail.py")
    anno = annos[0]
    clips_dir = anno.parent / "clips"
    videos = [p for p in sorted((clips_dir if clips_dir.is_dir() else anno.parent).rglob("*")) if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")]
    by_stem = {p.stem: p for p in videos}

    clips: list[Clip] = []
    t = START
    for i, (name, text) in enumerate(read_annotations(anno)):
        path = _resolve(name, clips_dir, by_stem)
        if path is None:
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        clips.append(
            Clip(
                store=INTEL_STORE,
                camera=INTEL_CAMERA,
                path=path,
                start=t,
                source="intel",
                ref=path.name,
                redact=True,
                description=text,
            )
        )
        t += timedelta(seconds=max(1.0, frames / fps) + gap)
        if limit and len(clips) >= limit:
            break
    if not clips:
        raise FileNotFoundError(f"{anno} names no clip found in {clips_dir}. Run: uv run python -m video_search inspect-intel")
    return clips
