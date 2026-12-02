"""From per-camera person boxes to zone occupancy and OISS ZoneMetric records.

Each person box becomes a floor point: the ray through a point of the box is met with a
horizontal plane. Ceiling cameras look down at people, so the default is the box center
at torso height (0.9 m) rather than the bottom edge on the floor, which a steep view puts
near the person's head. Cameras overlap, so points from different cameras that land
within a person's width of each other are merged into one person before counting.

A box cut off by the frame edge (within 1% of the width or height) holds only part of a
person, so its center isn't theirs, and the edge is also where a lens calibration is least
sure. Placed like a whole box, it can land far enough from the other cameras' point for the
same shopper to be counted twice. So a cut-off box goes last: it joins the nearest person
within 1.5 m, without moving them, and counts as a person of its own only when no other
camera has anyone near.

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


# A box within this share of the frame's width (or height) of its edge is cut off. Detectors
# don't always put a cut-off person's box right on the border, and with a fixed 4 px most of
# PeopleNet Transformer v2's boxes on a shopper half out of C0001025_v1's frame still counted alone.
EDGE_SHARE = 0.01
CUT_RADIUS = 1.5  # meters a cut-off box may sit from the person it joins


def cut_off(d: Detection, size: tuple[int, int], edge: float | None = None) -> bool:
    """Whether box d touches the edge of an image of size (width, height): within edge
    pixels, or by default within EDGE_SHARE of the width or height."""
    w, h = size
    ex, ey = (edge, edge) if edge is not None else (EDGE_SHARE * w, EDGE_SHARE * h)
    return d.x1 <= ex or d.y1 <= ey or d.x2 >= w - ex or d.y2 >= h - ey


def floor_points(
    detections: dict[str, list[Detection]],
    cameras: dict[str, Camera],
    frame: FloorFrame,
    placement: Placement = Placement(),
    label: str = "person",
    edge: float | None = None,
    offsets=None,
) -> list[tuple[str, float, float, float, bool]]:
    """(camera, x, y, score, cut off) in plan meters for every box of label that lands on the
    floor area. Cut off means the box touches the frame edge, as cut_off decides. offsets,
    a lab.perceive.offsets.FloorOffsets, moves each camera's points by its learned step."""
    out = []
    for cam_name, dets in detections.items():
        people = [d for d in dets if d.label == label]
        if not people:
            continue
        cam = cameras[cam_name]
        pix = np.array([placement.pixel(d) for d in people])
        plan = frame.to_plan(cam.to_floor(pix, placement.height))
        if offsets is not None:
            plan = plan + offsets.get(cam_name)
        inside = frame.contains(plan)
        out.extend(
            (cam_name, float(p[0]), float(p[1]), d.score, cut_off(d, cam.size, edge))
            for p, d, ok in zip(plan, people, inside)
            if ok
        )
    return out


def merge_views(
    points: Sequence[tuple], radius: float = 0.6, cut_radius: float = CUT_RADIUS
) -> list[FloorPoint]:
    """Greedy cross-camera merge: strongest point first; a point joins the nearest group
    within radius that has no point from its camera yet. A group's position is the
    score-weighted mean of its whole boxes' points, and its score the best of its points.

    Points are (camera, x, y, score) or (camera, x, y, score, cut off). Cut-off points go
    after every whole one: each joins the nearest group within cut_radius without moving
    it, or becomes a group of its own when none is near."""
    groups: list[dict] = []
    whole = [p[:4] for p in points if not (len(p) > 4 and p[4])]
    cut = [p[:4] for p in points if len(p) > 4 and p[4]]
    for batch, reach in ((whole, radius), (cut, cut_radius)):
        for cam, x, y, s in sorted(batch, key=lambda p: -p[3]):
            best, best_d = None, reach
            for g in groups:
                if cam in g["cams"]:
                    continue
                d = float(np.hypot(g["x"] - x, g["y"] - y))
                if d <= best_d:
                    best, best_d = g, d
            if best is None:
                groups.append(
                    {"cams": [cam], "pts": [(x, y, s)], "scores": [s], "x": x, "y": y}
                )
                continue
            best["cams"].append(cam)
            best["scores"].append(s)
            if batch is whole:
                best["pts"].append((x, y, s))
                w = np.array([p[2] for p in best["pts"]])
                best["x"] = float(np.average([p[0] for p in best["pts"]], weights=w))
                best["y"] = float(np.average([p[1] for p in best["pts"]], weights=w))
    return [
        FloorPoint(g["x"], g["y"], max(g["scores"]), tuple(sorted(g["cams"])))
        for g in groups
    ]


def zone_counts(
    people: Iterable[FloorPoint], zones: list[dict]
) -> dict[str, list[FloorPoint]]:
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
    window: int = 60  # seconds per ZoneMetric window; must divide an hour, so windows line up with the clock

    def __post_init__(self) -> None:
        check_window(self.window)

    def add(self, frame_no: int, people: list[FloorPoint]) -> dict[str, int]:
        in_zone = zone_counts(people, self.zones)
        self.frames.append(frame_no)
        for zid, ps in in_zone.items():
            self.counts.setdefault(zid, []).append(len(ps))
            self.scores.setdefault(zid, []).append([p.score for p in ps])
        return {zid: len(ps) for zid, ps in in_zone.items()}

    def time_of(self, frame_no: int) -> datetime:
        return self.start + timedelta(seconds=frame_no / self.fps)

    def windows(
        self, minutes: int | None = None, *, seconds: int | None = None
    ) -> list[tuple[datetime, datetime, list[int]]]:
        """(start, end, indexes into frames) per clock-aligned window: the series' own window,
        or minutes or seconds if given. The last window ends at the last frame's time, so a
        27-second scenario gives one 27-second window at the 60-second default."""
        if not self.frames:
            return []
        seconds = check_window(seconds or (minutes * 60 if minutes else self.window))
        span = timedelta(seconds=seconds)
        out: dict[datetime, list[int]] = {}
        for i, f in enumerate(self.frames):
            t = self.time_of(f)
            hour = t.replace(minute=0, second=0, microsecond=0)
            into = int((t - hour).total_seconds()) // seconds * seconds
            out.setdefault(hour + timedelta(seconds=into), []).append(i)
        result = []
        last = self.time_of(self.frames[-1] + 1)
        for ws, idx in sorted(out.items()):
            start = max(ws, self.time_of(self.frames[idx[0]]))
            end = min(ws + span, last)
            result.append((start, end, idx))
        return result

    def records(
        self, *, model: dict[str, str], scenario: str, minutes: int | None = None, seconds: int | None = None
    ) -> list[dict]:
        recs = []
        for start, end, idx in self.windows(minutes, seconds=seconds):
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
                        source_kind="people_counting",
                        id=f"zm-{zid}-{scenario}-{end:%H%M%S}",
                        subject=zid,
                        time=_iso(end),
                        model=model,
                        data=data,
                    )
                )
        return recs


def check_window(seconds: int) -> int:
    """A ZoneMetric window in seconds: whole seconds that divide an hour (10, 15, 30, 60, 300...),
    so every window starts on the clock and a day's windows from different runs line up."""
    if not isinstance(seconds, int) or seconds < 1 or 3600 % seconds:
        raise ValueError(f"window must be a whole number of seconds that divides an hour, such as 10, 30 or 60; got {seconds!r}")
    return seconds


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds")
