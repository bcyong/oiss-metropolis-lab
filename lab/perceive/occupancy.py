"""From per-camera person boxes to zone occupancy and OISS ZoneMetric records.

Each person box becomes a floor point: the ray through a point of the box is met with a
horizontal plane. Ceiling cameras look down at people, so the default is the box center
at torso height (0.9 m) rather than the bottom edge on the floor, which a steep view puts
near the person's head. Cameras overlap, so points from different cameras that land
within a person's width of each other are merged into one person before counting.

ZoneMetric then carries, per zone and 1-minute window, the mean and peak number of
people in the zone over the window's frames, and the mean detection score of the people
counted as its confidence. Only those aggregates leave: no box, point or crop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable, Sequence

import numpy as np

from lab.oiss import make_record

from lab.detectors.boxes import Detection
from .geometry import Camera, point_in_polygon
from .store import STORE, FloorFrame


@dataclass(frozen=True)
class FloorPoint:
    x: float  # OISS floor-plan meters
    y: float
    score: float
    cameras: tuple[str, ...]


@dataclass(frozen=True)
class Placement:
    """How a box becomes a floor point."""

    anchor: str = "center"  # center or bottom of the box
    height: float = 0.9  # meters above the floor that anchor is assumed to be

    def pixel(self, d: Detection) -> tuple[float, float]:
        if self.anchor == "bottom":
            return ((d.x1 + d.x2) / 2, d.y2)
        return d.center


def floor_points(
    detections: dict[str, list[Detection]],
    cameras: dict[str, Camera],
    frame: FloorFrame,
    placement: Placement = Placement(),
    label: str = "person",
) -> list[tuple[str, float, float, float]]:
    """(camera, x, y, score) in plan meters for every box of label that lands on the floor area."""
    out = []
    for cam_name, dets in detections.items():
        people = [d for d in dets if d.label == label]
        if not people:
            continue
        pix = np.array([placement.pixel(d) for d in people])
        plan = frame.to_plan(cameras[cam_name].to_floor(pix, placement.height))
        inside = frame.contains(plan)
        out.extend((cam_name, float(p[0]), float(p[1]), d.score) for p, d, ok in zip(plan, people, inside) if ok)
    return out


def merge_views(points: Sequence[tuple[str, float, float, float]], radius: float = 0.6) -> list[FloorPoint]:
    """Greedy cross-camera merge: strongest point first; a point joins the nearest group
    within radius that has no point from its camera yet. A group's position is the
    score-weighted mean, and its score the best of its points."""
    groups: list[dict] = []
    for cam, x, y, s in sorted(points, key=lambda p: -p[3]):
        best, best_d = None, radius
        for g in groups:
            if cam in g["cams"]:
                continue
            d = float(np.hypot(g["x"] - x, g["y"] - y))
            if d <= best_d:
                best, best_d = g, d
        if best is None:
            groups.append({"cams": [cam], "pts": [(x, y, s)], "x": x, "y": y})
        else:
            best["cams"].append(cam)
            best["pts"].append((x, y, s))
            w = np.array([p[2] for p in best["pts"]])
            best["x"] = float(np.average([p[0] for p in best["pts"]], weights=w))
            best["y"] = float(np.average([p[1] for p in best["pts"]], weights=w))
    return [FloorPoint(g["x"], g["y"], max(p[2] for p in g["pts"]), tuple(sorted(g["cams"]))) for g in groups]


def zone_counts(people: Iterable[FloorPoint], zones: list[dict]) -> dict[str, list[FloorPoint]]:
    polys = {z["id"]: [(p["x"], p["y"]) for p in z["polygon"]] for z in zones}
    found: dict[str, list[FloorPoint]] = {zid: [] for zid in polys}
    for person in people:
        for zid, poly in polys.items():
            if point_in_polygon(person.x, person.y, poly):
                found[zid].append(person)
    return found


@dataclass
class OccupancySeries:
    """Per-frame people in each zone for one scenario, rolled up into windows on demand."""

    zones: list[dict]
    start: datetime  # wall-clock time of frame 0
    fps: float
    frames: list[int] = field(default_factory=list)
    counts: dict[str, list[int]] = field(default_factory=dict)
    scores: dict[str, list[list[float]]] = field(default_factory=dict)

    def add(self, frame_no: int, people: list[FloorPoint]) -> dict[str, int]:
        in_zone = zone_counts(people, self.zones)
        self.frames.append(frame_no)
        for zid, ps in in_zone.items():
            self.counts.setdefault(zid, []).append(len(ps))
            self.scores.setdefault(zid, []).append([p.score for p in ps])
        return {zid: len(ps) for zid, ps in in_zone.items()}

    def time_of(self, frame_no: int) -> datetime:
        return self.start + timedelta(seconds=frame_no / self.fps)

    def windows(self, minutes: int = 1) -> list[tuple[datetime, datetime, list[int]]]:
        """(start, end, indexes into frames) per clock-aligned window. The last window ends
        at the last frame's time, so a 27-second scenario gives one 27-second window."""
        if not self.frames:
            return []
        span = timedelta(minutes=minutes)
        out: dict[datetime, list[int]] = {}
        for i, f in enumerate(self.frames):
            t = self.time_of(f)
            floor = t.replace(second=0, microsecond=0)
            floor -= timedelta(minutes=floor.minute % minutes)
            out.setdefault(floor, []).append(i)
        result = []
        last = self.time_of(self.frames[-1] + 1)
        for ws, idx in sorted(out.items()):
            start = max(ws, self.time_of(self.frames[idx[0]]))
            end = min(ws + span, last)
            result.append((start, end, idx))
        return result

    def records(self, *, model: dict[str, str], scenario: str, minutes: int = 1) -> list[dict]:
        recs = []
        for start, end, idx in self.windows(minutes):
            for zone in self.zones:
                zid = zone["id"]
                counts = [self.counts[zid][i] for i in idx]
                scores = [s for i in idx for s in self.scores[zid][i]]
                data = {
                    "window": {"start": _iso(start), "end": _iso(end)},
                    "location": {"zone": zid},
                    "metrics": {
                        "avgOccupancy": round(float(np.mean(counts)), 2),
                        "peakOccupancy": int(max(counts)),
                    },
                }
                if scores:
                    data["confidence"] = round(float(np.mean(scores)), 3)
                recs.append(
                    make_record(
                        "ZoneMetric",
                        store=STORE,
                        device="people-counter",
                        id=f"zm-{zid}-{scenario}-{end:%H%M%S}",
                        subject=zid,
                        time=_iso(end),
                        model=model,
                        data=data,
                    )
                )
        return recs


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds")
