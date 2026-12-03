"""Read what DeepStream's nvmsgconv wrote: one minimal-schema JSON message per frame.

With payload-type=1 (the minimal DeepStream schema) and msg2p-newapi=1, nvmsgconv builds a
message from each frame's own metadata:

    {"version": "4.0", "id": "<frame number>", "@timestamp": "...", "sensorId": "<camera>",
     "objects": ["<track id>|<left>|<top>|<right>|<bottom>|<label>", ...]}

An object can carry more fields after the label: "#" and a secondary classifier's labels,
and, in builds changed to add it, the detector's score. The score is read when the last
field is a number from 0 to 1; DeepStream's stock build leaves it out. Without a tracker the
track id is DeepStream's untracked id, 2^64 - 1 (or -1), read here as None.

debug-payload-dir writes the messages to files. How it names and splits them isn't
documented, so every file in the folder is read, and a file may hold one message, several
in a row, or a JSON list of them.

The boxes are in the pipeline's pixels: the left sensor, 896x672. If they reach past the
sensor's width they were scaled to the whole 1792-pixel stereo frame instead, and are
scaled back (read.scaled says so).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from lab.detectors.boxes import Detection

UNTRACKED = {2**64 - 1, -1, 2**32 - 1}


@dataclass(frozen=True)
class Box:
    track: int | None
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float | None

    def detection(self, default_score: float = 1.0) -> Detection:
        return Detection(self.label, self.score if self.score is not None else default_score, self.x1, self.y1, self.x2, self.y2)


@dataclass
class CameraPayloads:
    """Every frame's boxes from one camera's run."""

    frames: dict[int, list[Box]] = field(default_factory=dict)
    sensor_ids: set[str] = field(default_factory=set)
    messages: int = 0
    rejected: list[str] = field(default_factory=list)  # why an object or message couldn't be read
    scaled: bool = False  # boxes were in stereo-frame pixels and were halved across

    @property
    def has_scores(self) -> bool:
        return any(b.score is not None for boxes in self.frames.values() for b in boxes)

    @property
    def has_tracks(self) -> bool:
        return any(b.track is not None for boxes in self.frames.values() for b in boxes)

    def detections(self, frame: int, label: str = "person") -> list[Detection]:
        return [b.detection() for b in self.frames.get(frame, []) if b.label == label]


def parse_object(text: str) -> Box:
    parts = [p.strip() for p in str(text).split("|")]
    if len(parts) < 6:
        raise ValueError(f"expected id|left|top|right|bottom|label, got {text!r}")
    track = _track(parts[0])
    x1, y1, x2, y2 = (float(v) for v in parts[1:5])
    score = None
    if len(parts) > 6:
        try:
            last = float(parts[-1])
            if 0.0 <= last <= 1.0:
                score = last
        except ValueError:
            pass
    return Box(track, normalize_label(parts[5]), x1, y1, x2, y2, score)


def _track(text: str) -> int | None:
    try:
        track = int(text)
    except ValueError:
        try:
            track = int(float(text))
        except ValueError:
            return None
    return None if track in UNTRACKED or track >= 2**63 else track


def normalize_label(label: str) -> str:
    """PeopleNet's labels file may say Person or person; the lab says person."""
    return label.strip().lower()


def messages(text: str) -> list[dict]:
    """Every JSON object in a file: one, several in a row, or a list of them."""
    decoder = json.JSONDecoder()
    found, i = [], 0
    while i < len(text):
        while i < len(text) and text[i] in " \t\r\n,\x00":
            i += 1
        if i >= len(text):
            break
        value, i = decoder.raw_decode(text, i)
        if isinstance(value, list):
            found.extend(v for v in value if isinstance(v, dict))
        elif isinstance(value, dict):
            found.append(value)
    return found


def frame_number(msg: dict) -> int:
    for key in ("id", "frameId", "frame"):
        if key in msg:
            return int(float(msg[key]))
    raise ValueError("message has no frame number (id)")


def read(folder: Path, sensor_width: int = 896) -> CameraPayloads:
    out = CameraPayloads()
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != "gst-launch.log") if folder.exists() else []
    for path in files:
        try:
            found = messages(path.read_text(errors="replace"))
        except ValueError as e:
            out.rejected.append(f"{path.name}: not JSON ({e})")
            continue
        for msg in found:
            out.messages += 1
            if "objects" not in msg:
                out.rejected.append(f"{path.name}: a message without an objects list (not the minimal schema)")
                continue
            try:
                frame = frame_number(msg)
            except ValueError as e:
                out.rejected.append(f"{path.name}: {e}")
                continue
            sensor = msg.get("sensorId") or msg.get("sensor")
            if isinstance(sensor, str):
                out.sensor_ids.add(sensor)
            boxes = out.frames.setdefault(frame, [])
            for obj in msg.get("objects") or []:
                try:
                    box = parse_object(obj)
                except ValueError as e:
                    out.rejected.append(f"{path.name}: {e}")
                    continue
                if box not in boxes:
                    boxes.append(box)
    widest = max((b.x2 for boxes in out.frames.values() for b in boxes), default=0.0)
    if widest > sensor_width + 2:
        out.scaled = True
        out.frames = {
            f: [Box(b.track, b.label, b.x1 / 2, b.y1, b.x2 / 2, b.y2, b.score) for b in boxes]
            for f, boxes in out.frames.items()
        }
    return out
