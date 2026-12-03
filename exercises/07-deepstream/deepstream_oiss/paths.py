"""From DeepStream's per-camera tracks to OISS ShopperPath records.

nvtracker gives each person an ID within one camera. A shopper under three overlapping
cameras has three IDs, and one path per ID would count them three times. So each tracked box
is cast to the floor plan, as exercise 1 casts boxes, and two cameras' tracks are joined into
one shopper when their floor points stay within 0.6 m of each other for long enough: 8
frames, or half the shorter track if it's shorter than 16. Tracks are joined strongest pair
first, and never so that one shopper holds two of a camera's tracks at the same time.

A shopper's position in a frame is the mean of its tracks' points there, preferring whole
boxes over ones cut off by the frame edge. Paths keep one point a second, as the OISS
simulator's tracker feed does, and each path id comes from a random salt, so it says nothing
about the person and can't be linked to another run. Paths shorter than a second are dropped.
"""

from __future__ import annotations

import hashlib
import math
import secrets
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from lab.oiss import make_record
from lab.perceive.geometry import Camera, point_in_polygon
from lab.perceive.occupancy import CUT_RADIUS, Placement, cut_off
from lab.perceive.store import STORE, FloorFrame

from .payloads import CameraPayloads

JOIN_RADIUS = 0.6  # meters, as exercise 1 merges cameras' points into one person
JOIN_FRAMES = 8
MIN_FRAMES_S = 1.0  # a path must last this long
ROTATION_S = 900  # a path id lasts at most 15 minutes
DEVICE = "deepstream-tracker"

Key = tuple[str, int]  # (camera, DeepStream track id)


@dataclass(frozen=True)
class TrackPoint:
    camera: str
    track: int
    x: float
    y: float
    cut: bool


@dataclass
class Shopper:
    tracks: set[Key]
    frames: list[int] = field(default_factory=list)
    xy: list[tuple[float, float]] = field(default_factory=list)


def track_points(
    payloads: dict[str, CameraPayloads],
    cameras: dict[str, Camera],
    floor: FloorFrame,
    placement: Placement = Placement(),
    label: str = "person",
) -> dict[int, list[TrackPoint]]:
    """Every tracked box that lands on the floor area, by frame."""
    out: dict[int, list[TrackPoint]] = defaultdict(list)
    for name, cam_payloads in payloads.items():
        cam = cameras[name]
        for frame, boxes in cam_payloads.frames.items():
            tracked = [b for b in boxes if b.track is not None and b.label == label]
            if not tracked:
                continue
            dets = [b.detection() for b in tracked]
            pix = np.array([placement.pixel(d) for d in dets])
            plan = floor.to_plan(cam.to_floor(pix, placement.height))
            inside = floor.contains(plan)
            for b, d, p, ok in zip(tracked, dets, plan, inside):
                if ok:
                    out[frame].append(TrackPoint(name, b.track, float(p[0]), float(p[1]), cut_off(d, cam.size)))
    return dict(out)


def join(points: dict[int, list[TrackPoint]]) -> list[Shopper]:
    """Group per-camera tracks into shoppers, then place each shopper frame by frame."""
    near: dict[tuple[Key, Key], int] = defaultdict(int)
    seen: dict[Key, set[int]] = defaultdict(set)
    for frame, pts in points.items():
        for p in pts:
            seen[(p.camera, p.track)].add(frame)
        for i, a in enumerate(pts):
            for b in pts[i + 1:]:
                if a.camera == b.camera:
                    continue
                reach = CUT_RADIUS if (a.cut or b.cut) else JOIN_RADIUS
                if math.hypot(a.x - b.x, a.y - b.y) <= reach:
                    pair = tuple(sorted([(a.camera, a.track), (b.camera, b.track)]))
                    near[pair] += 1

    group: dict[Key, int] = {k: i for i, k in enumerate(seen)}
    members: dict[int, set[Key]] = {i: {k} for k, i in group.items()}

    def clash(g1: int, g2: int) -> bool:
        for k1 in members[g1]:
            for k2 in members[g2]:
                if k1[0] == k2[0] and len(seen[k1] & seen[k2]) > 2:
                    return True
        return False

    for (a, b), n in sorted(near.items(), key=lambda kv: -kv[1]):
        shorter = min(len(seen[a]), len(seen[b]))
        if n < min(JOIN_FRAMES, max(3, shorter // 2)):
            continue
        ga, gb = group[a], group[b]
        if ga == gb or clash(ga, gb):
            continue
        for k in members[gb]:
            group[k] = ga
        members[ga] |= members.pop(gb)

    shoppers = {g: Shopper(set(ks)) for g, ks in members.items()}
    for frame in sorted(points):
        by_group: dict[int, list[TrackPoint]] = defaultdict(list)
        for p in points[frame]:
            by_group[group[(p.camera, p.track)]].append(p)
        for g, pts in by_group.items():
            use = [p for p in pts if not p.cut] or pts
            shoppers[g].frames.append(frame)
            shoppers[g].xy.append((float(np.mean([p.x for p in use])), float(np.mean([p.y for p in use]))))
    return [s for s in shoppers.values() if s.frames]


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds")


def zone_of(xy: np.ndarray, zones: list[dict]) -> str | None:
    """The zone holding most of a path's points, if any holds one."""
    best, best_n = None, 0
    for z in zones:
        poly = [(q["x"], q["y"]) for q in z["polygon"]]
        n = sum(point_in_polygon(x, y, poly) for x, y in xy)
        if n > best_n:
            best, best_n = z["id"], n
    return best


def path_records(
    shoppers: list[Shopper],
    start: datetime,
    fps: float,
    zones: list[dict],
    *,
    model: dict[str, str],
    provenance: dict,
    salt: str | None = None,
) -> list[dict]:
    salt = salt or secrets.token_hex(16)
    out = []
    for n, s in enumerate(shoppers):
        secs = np.asarray(s.frames, float) / fps
        if secs[-1] - secs[0] < MIN_FRAMES_S:
            continue
        plan = np.asarray(s.xy, float)
        for seg0 in np.arange(secs[0], secs[-1], ROTATION_S):
            seg1 = min(secs[-1], seg0 + ROTATION_S - 1e-6)
            marks = np.unique(np.concatenate([[seg0], np.arange(math.ceil(seg0), math.floor(seg1) + 1, 1.0), [seg1]]))
            if len(marks) < 2:
                continue
            xs = np.interp(marks, secs, plan[:, 0])
            ys = np.interp(marks, secs, plan[:, 1])
            points = [
                {"t": _iso(start + timedelta(seconds=float(t))), "x": round(float(x), 2), "y": round(float(y), 2)}
                for t, x, y in zip(marks, xs, ys)
            ]
            seg = int((seg0 - secs[0]) // ROTATION_S)
            path_id = "path-" + hashlib.sha256(f"{salt}:{n}:{seg}".encode()).hexdigest()[:8]
            data = {
                "window": {"start": points[0]["t"], "end": points[-1]["t"]},
                "objectClass": "Human",
                "idValidUntil": _iso(start + timedelta(seconds=float(seg0 + ROTATION_S))),
                "points": points,
                "provenance": dict(provenance),
            }
            zone = zone_of(np.column_stack([xs, ys]), zones)
            if zone:
                data["location"] = {"zone": zone}
            out.append(
                make_record(
                    "ShopperPath",
                    store=STORE,
                    device=DEVICE,
                    source_kind="shopper_tracking",
                    id="pending",
                    subject=path_id,
                    time=points[-1]["t"],
                    model=model,
                    data=data,
                )
            )
    return out


def number(records: list[dict], date: datetime, first: int = 1) -> list[dict]:
    """Give paths their ids in time order: sp-<date>-0001 and on, across a whole store day."""
    records.sort(key=lambda r: (r["time"], r["subject"]))
    for n, r in enumerate(records, first):
        r["id"] = f"sp-{date:%Y%m%d}-{n:04d}"
    return records
