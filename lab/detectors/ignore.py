"""Ignore zones: spots in a camera's view where the detector keeps finding a person who isn't there.

A detector trained on people sees them in things that never move: a hanging lamp, a
mannequin, a privacy blur painted over a screen. Installers handle this the same way
everywhere, with a mask per camera (DeepStream's nvdsanalytics calls them ROI filters),
drawn once and kept with the camera's setup. Here the mask is learned instead:

  1. Run the detector over the whole clip, a frame every few.
  2. Per camera, group person boxes that land in the same place (IoU at least 0.6).
  3. A group becomes a zone when its boxes turn up through the whole clip: in at least a
     quarter of the frames overall, and in at least a tenth of each quarter of the clip.

The whole-clip test is what keeps shoppers out. A shopper browsing a shelf can stand
still for several seconds, so "never moved for a while" would mask them; nobody stands
in one spot from the first minute of a clip to the last. A real install would learn its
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
MIN_PART_SHARE = 0.1  # of the frames in each part of the clip
PARTS = 4


@dataclass(frozen=True)
class IgnoreZone:
    x1: float
    y1: float
    x2: float
    y2: float
    share: float  # share of the frames looked at that had a box here
    score: float  # median person score of those boxes

    @property
    def box(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], float)


@dataclass
class IgnoreZones:
    """Per camera, the zones whose person boxes are dropped."""

    cameras: dict[str, list[IgnoreZone]] = field(default_factory=dict)
    drop_iou: float = DROP_IOU
    note: str = ""  # how the zones were learned, for whoever opens the file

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
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> IgnoreZones:
        return cls.from_json(json.loads(Path(path).read_text()))


def learn(
    frames: list[Mapping[str, list[Detection]]],
    *,
    group_iou: float = GROUP_IOU,
    min_share: float = MIN_SHARE,
    min_part_share: float = MIN_PART_SHARE,
    parts: int = PARTS,
) -> IgnoreZones:
    """Zones from the person boxes of each frame looked at, in clip order:
    frames[t] is {camera: boxes} for the t-th frame."""
    n = len(frames)
    if n == 0:
        return IgnoreZones()
    cameras = sorted({c for f in frames for c in f})
    edges = np.linspace(0, n, parts + 1).round().astype(int)
    out: dict[str, list[IgnoreZone]] = {}
    for cam in cameras:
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
        zones = []
        for g in groups:
            share = len(g["frames"]) / n
            if share < min_share:
                continue
            ts = np.array(sorted(g["frames"]))
            part_shares = [
                np.count_nonzero((ts >= a) & (ts < b)) / max(b - a, 1)
                for a, b in pairwise(edges)
            ]
            if min(part_shares) < min_part_share:
                continue
            x1, y1, x2, y2 = (float(v) for v in g["ref"])
            zones.append(
                IgnoreZone(
                    round(x1, 1),
                    round(y1, 1),
                    round(x2, 1),
                    round(y2, 1),
                    round(share, 3),
                    round(float(np.median(g["scores"])), 3),
                )
            )
        if zones:
            out[cam] = sorted(zones, key=lambda z: -z.share)
    note = (
        f"Learned from {n} frames: person boxes in the same place (IoU {group_iou}) in at least "
        f"{min_share:.0%} of them and {min_part_share:.0%} of each {parts}th of the clip. "
        f"Person boxes overlapping a zone by IoU {DROP_IOU} or more are dropped."
    )
    return IgnoreZones(out, DROP_IOU, note)


def learn_from_frames(
    detector,
    frames: Iterable[Mapping[str, np.ndarray]],
    log=None,
    **options,
) -> IgnoreZones:
    """Run detector over {camera: image} frames, then learn() from its boxes."""
    seen = []
    for i, images in enumerate(frames, 1):
        seen.append({cam: detector.infer(image)[0] for cam, image in images.items()})
        if log and i % 25 == 0:
            log(f"  {i} frames")
    return learn(seen, **options)
