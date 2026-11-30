"""Ignore zones: spots in a camera's view where the detector keeps finding a person who isn't there.

A detector trained on people sees them in things that never move: a hanging lamp, a
mannequin, a privacy blur painted over a screen. Installers handle this the same way
everywhere, with a mask per camera (DeepStream's nvdsanalytics calls them ROI filters),
drawn once and kept with the camera's setup. Here the mask is learned, and a zone can
also be drawn by hand for what learning can't tell from a shopper:

  1. Run the detector over the whole clip, a frame every few.
  2. Per camera, group person boxes that land in the same place (IoU at least 0.6).
  3. A group becomes a zone when its boxes turn up through the whole clip: in at least a
     quarter of the frames overall, and at least once in each quarter of the clip.

The whole-clip test is what keeps shoppers out. A shopper browsing a shelf can stand
still for several seconds, so "never moved for a while" would mask them; nobody stands
in one spot from the first minute of a clip to the last. On the Perceive site03 clip the
lamp a camera calls a person had boxes in 31% of frames and in every quarter, while the
busiest spot a still shopper made was 14%, all of it in one or two quarters. Detections
near the threshold flicker, which is why each quarter needs a box only once.

A spot the detector only sometimes sees, such as a privacy blur that scores near the
threshold, looks just like a shopper who stopped a while. Draw that one by hand. A real install would learn its
zones from hours when the store is closed, which this public data doesn't have.

At run time, a person box that overlaps a zone by IoU 0.5 or more is dropped. Someone
walking past a zone overlaps it only partly, so they still count.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

from .boxes import Detection, iou

GROUP_IOU = 0.6  # boxes this alike are the same spot
DROP_IOU = 0.5  # a person box this alike to a zone is dropped
MIN_SHARE = 0.25  # of all frames looked at
MIN_PART_SHARE = 0.01  # of the frames in each part of the clip: once is enough
PARTS = 4


@dataclass(frozen=True)
class IgnoreZone:
    x1: float
    y1: float
    x2: float
    y2: float
    share: float = 0.0  # share of the frames looked at that had a box here
    score: float = 0.0  # median person score of those boxes
    source: str = "learned"  # or "drawn", by hand

    @property
    def box(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], float)


@dataclass
class IgnoreZones:
    """Per camera, the zones whose person boxes are dropped."""

    cameras: dict[str, list[IgnoreZone]] = field(default_factory=dict)
    drop_iou: float = DROP_IOU
    note: str = ""  # how the zones were learned, for whoever opens the file
    near_misses: dict[str, list[dict]] = field(
        default_factory=dict
    )  # busiest spots that fell short

    def for_camera(self, camera: str) -> list[IgnoreZone]:
        return self.cameras.get(camera, [])

    def split(
        self, camera: str, detections: list[Detection]
    ) -> tuple[list[Detection], list[Detection]]:
        """(kept, dropped): person boxes that match one of camera's zones are dropped."""
        zones = self.for_camera(camera)
        if not zones:
            return list(detections), []
        boxes = np.stack([z.box for z in zones])
        kept, dropped = [], []
        for d in detections:
            if (
                d.label == "person"
                and iou(np.array([d.x1, d.y1, d.x2, d.y2], float), boxes).max()
                >= self.drop_iou
            ):
                dropped.append(d)
            else:
                kept.append(d)
        return kept, dropped

    def to_json(self) -> dict:
        return {
            "note": self.note,
            "dropIoU": self.drop_iou,
            "cameras": {c: [asdict(z) for z in zs] for c, zs in self.cameras.items()},
            "nearMisses": self.near_misses,
        }

    @classmethod
    def from_json(cls, node: dict) -> IgnoreZones:
        return cls(
            {
                c: [IgnoreZone(**z) for z in zs]
                for c, zs in node.get("cameras", {}).items()
            },
            float(node.get("dropIoU", DROP_IOU)),
            node.get("note", ""),
            node.get("nearMisses", {}),
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> IgnoreZones:
        return cls.from_json(json.loads(Path(path).read_text()))


def spots(
    frames: list[Mapping[str, list[Detection]]],
    *,
    group_iou: float = GROUP_IOU,
    parts: int = PARTS,
) -> dict[str, list[dict]]:
    """Per camera, every place person boxes landed, busiest first: its median box, the share
    of frames with a box there, that share in each part of the clip, and the median score.
    frames[t] is {camera: boxes} for the t-th frame looked at, in clip order."""
    n = len(frames)
    if n == 0:
        return {}
    edges = np.linspace(0, n, parts + 1).round().astype(int)
    out: dict[str, list[dict]] = {}
    for cam in sorted({c for f in frames for c in f}):
        groups: list[dict] = []  # each: ref box, boxes, scores, frame indices
        for t, f in enumerate(frames):
            for d in f.get(cam, []):
                if d.label != "person":
                    continue
                box = np.array([d.x1, d.y1, d.x2, d.y2], float)
                best, best_iou = None, group_iou
                for g in groups:
                    if t in g["frames"]:
                        continue  # one box per spot per frame
                    v = float(iou(g["ref"], box[None])[0])
                    if v >= best_iou:
                        best, best_iou = g, v
                if best is None:
                    groups.append(
                        {"ref": box, "boxes": [box], "scores": [d.score], "frames": {t}}
                    )
                else:
                    best["boxes"].append(box)
                    best["scores"].append(d.score)
                    best["frames"].add(t)
                    best["ref"] = np.median(np.stack(best["boxes"]), axis=0)
        found = []
        for g in groups:
            ts = np.array(sorted(g["frames"]))
            found.append(
                {
                    "box": [round(float(v), 1) for v in g["ref"]],
                    "share": round(len(ts) / n, 3),
                    "partShares": [
                        round(np.count_nonzero((ts >= a) & (ts < b)) / max(b - a, 1), 3)
                        for a, b in pairwise(edges)
                    ],
                    "score": round(float(np.median(g["scores"])), 3),
                }
            )
        out[cam] = sorted(found, key=lambda g: -g["share"])
    return out


def learn(
    frames: list[Mapping[str, list[Detection]]],
    *,
    group_iou: float = GROUP_IOU,
    min_share: float = MIN_SHARE,
    min_part_share: float = MIN_PART_SHARE,
    parts: int = PARTS,
    near_misses: int = 3,
) -> IgnoreZones:
    """Zones from the person boxes of each frame looked at, in clip order:
    frames[t] is {camera: boxes} for the t-th frame. The busiest spots that fell short
    are kept as near misses, to show how close they came."""
    n = len(frames)
    if n == 0:
        return IgnoreZones()
    out: dict[str, list[IgnoreZone]] = {}
    misses: dict[str, list[dict]] = {}
    for cam, found in spots(frames, group_iou=group_iou, parts=parts).items():
        zones = []
        for g in found:
            if g["share"] >= min_share and min(g["partShares"]) >= min_part_share:
                zones.append(IgnoreZone(*g["box"], g["share"], g["score"]))
            elif len(misses.setdefault(cam, [])) < near_misses:
                misses[cam].append(g)
        if zones:
            out[cam] = zones
    note = (
        f"Learned from {n} frames: person boxes in the same place (IoU {group_iou}) in at least "
        f"{min_share:.0%} of them and "
        + (
            "at least once"
            if min_part_share <= MIN_PART_SHARE
            else f"{min_part_share:.0%}"
        )
        + f" in each {parts}th of the clip. "
        f"Person boxes overlapping a zone by IoU {DROP_IOU} or more are dropped."
    )
    return IgnoreZones(out, DROP_IOU, note, {c: m for c, m in misses.items() if m})


def parse_zone(text: str) -> tuple[str, IgnoreZone]:
    """'C0001053_v5:714,63,894,356' -> (camera, a zone drawn by hand), for command lines."""
    cam, _, box = text.partition(":")
    coords = [float(v) for v in box.split(",")]
    if not cam or len(coords) != 4 or coords[2] <= coords[0] or coords[3] <= coords[1]:
        raise ValueError(
            f"a zone is CAMERA:x1,y1,x2,y2 with x2 > x1 and y2 > y1, not {text!r}"
        )
    return cam, IgnoreZone(*coords, source="drawn")


def with_drawn(zones: IgnoreZones, drawn: list[tuple[str, IgnoreZone]]) -> IgnoreZones:
    """zones plus the ones drawn by hand. A near miss a drawn zone covers is no longer one."""
    for cam, z in drawn:
        zones.cameras.setdefault(cam, []).append(z)
        if cam in zones.near_misses:
            zones.near_misses[cam] = [
                g
                for g in zones.near_misses[cam]
                if float(iou(z.box, np.array([g["box"]], float))[0]) < zones.drop_iou
            ]
    if drawn:
        zones.note += (
            f" {len(drawn)} zone{'s' if len(drawn) > 1 else ''} drawn by hand."
        )
    return zones


def boxes_to_json(frames: list[Mapping[str, list[Detection]]]) -> list[dict]:
    """The boxes a learning pass saw, so zones can be learned again without the detector."""
    return [
        {
            cam: [[d.label, d.score, d.x1, d.y1, d.x2, d.y2] for d in ds]
            for cam, ds in f.items()
        }
        for f in frames
    ]


def boxes_from_json(node: list[dict]) -> list[dict[str, list[Detection]]]:
    return [
        {
            cam: [Detection(str(r[0]), *(float(v) for v in r[1:])) for r in ds]
            for cam, ds in f.items()
        }
        for f in node
    ]


def detect_frames(
    detector, frames: Iterable[Mapping[str, np.ndarray]], log=None
) -> list[dict[str, list[Detection]]]:
    """Run detector over {camera: image} frames, returning {camera: boxes} per frame."""
    seen = []
    for i, images in enumerate(frames, 1):
        seen.append({cam: detector.infer(image)[0] for cam, image in images.items()})
        if log and i % 25 == 0:
            log(f"  {i} frames")
    return seen


def learn_from_frames(
    detector, frames: Iterable[Mapping[str, np.ndarray]], log=None, **options
) -> IgnoreZones:
    """Run detector over {camera: image} frames, then learn() from its boxes."""
    return learn(detect_frames(detector, frames, log), **options)
