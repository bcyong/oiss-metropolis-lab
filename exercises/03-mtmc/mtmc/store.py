"""The lab store lab-smartspaces: its StoreLayout and its shopper paths as OISS records.

OISS puts the floor plan's origin at its southwest corner, with x east and y north, in
meters. SmartSpaces' world frame is already metric with z up, so the plan takes its +x as
east and +y as north and only shifts the origin, to just below and left of everywhere a
person or camera is. Floor is the `Floor` transform below; everything that leaves for
OISS goes through it.

A ShopperPath is one person's path for at most 15 minutes, under an id made fresh from a
random salt, so ids can't be linked across rotations or runs and say nothing about the
person. Points are kept at one per second, as the OISS simulator's tracker feed does.
"""

from __future__ import annotations

import hashlib
import math
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from lab.oiss import Day, make_record
from .fusion import GlobalTrack
from .smartspaces import Scene

STORE = "lab-smartspaces"
ZONE = "sales-floor"
DEVICE = "mtmc"
ROTATION_S = 900
TIMEZONE = "America/Los_Angeles"


@dataclass(frozen=True)
class Floor:
    """World meters to OISS floor-plan meters: a shift, and the plan's size."""

    x0: float
    y0: float
    width: float
    depth: float

    def to_plan(self, xy: np.ndarray) -> np.ndarray:
        p = np.asarray(xy, dtype=float).reshape(-1, 2) - [self.x0, self.y0]
        return np.clip(p, [0, 0], [self.width, self.depth])

    @classmethod
    def around(cls, points: np.ndarray, margin: float = 1.0) -> "Floor":
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        lo = np.floor((pts.min(0) - margin) * 2) / 2
        hi = np.ceil((pts.max(0) + margin) * 2) / 2
        return cls(float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1]))


def floor_for(scene: Scene) -> Floor:
    """Fit the plan to where people walk (the ground truth) and where the cameras stand."""
    cams = np.array([c.pose.position[:2] for c in scene.cameras])
    if scene.truth is not None and len(scene.truth):
        people = scene.truth[:: max(1, len(scene.truth) // 20000), 7:9]
    else:
        people = np.concatenate([c.footprint() for c in scene.cameras] or [cams])
        centre = cams.mean(0)
        people = people[np.linalg.norm(people - centre, axis=1) < 40]
    return Floor.around(np.vstack([people, cams]))


def _r(v: float, nd: int = 2) -> float:
    return round(float(v), nd)


def layout(scene: Scene, floor: Floor, when: datetime) -> dict:
    w, d = floor.width, floor.depth
    cameras = []
    for c in scene.cameras:
        x, y = floor.to_plan(np.array(c.pose.position[:2]))[0]
        reach = c.footprint()
        far = float(np.nanmax(np.linalg.norm(reach - np.array(c.pose.position[:2]), axis=1))) if len(reach) else 15.0
        cameras.append(
            {
                "id": c.oiss_id,
                "position": {"x": _r(x), "y": _r(y), "z": _r(max(0.0, c.pose.position[2]))},
                "yaw": _r(c.pose.yaw, 1),
                "pitch": _r(max(-90.0, min(90.0, c.pose.pitch)), 1),
                "hfov": _r(c.pose.hfov, 1),
                "vfov": _r(c.pose.vfov, 1),
                "range": _r(min(max(far, 1.0), 40.0), 1),
                "covers": [ZONE],
            }
        )
    return make_record(
        "StoreLayout",
        store=STORE,
        device="layout",
        source_kind="space_planning",
        id=f"map-{STORE}-{when:%Y-%m-%d}",
        subject=STORE,
        time=when - timedelta(hours=3),
        data={
            "store": {
                "id": STORE,
                "name": f"Lab SmartSpaces store ({scene.name})",
                "timezone": TIMEZONE,
                "floor": {"width": w, "depth": d, "units": "m"},
            },
            "zones": [
                {
                    "id": ZONE,
                    "name": "Sales floor",
                    "kind": "other",
                    "polygon": [{"x": 0, "y": 0}, {"x": w, "y": 0}, {"x": w, "y": d}, {"x": 0, "y": d}],
                }
            ],
            "cameras": cameras,
        },
    )


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds") if t.microsecond else t.isoformat(timespec="seconds")


def path_records(tracks: list[GlobalTrack], floor: Floor, start: datetime, fps: float, model: dict[str, str],
                 salt: str | None = None) -> list[dict]:
    """ShopperPath records for fused tracks: one per person per 15 minutes, points once a second."""
    salt = salt or secrets.token_hex(16)
    out = []
    for t in tracks:
        secs = t.frames / fps
        plan = floor.to_plan(t.xy)
        first, last = secs[0], secs[-1]
        for seg0 in np.arange(first, last, ROTATION_S):
            seg1 = min(last, seg0 + ROTATION_S - 1e-6)
            marks = np.arange(math.ceil(seg0), math.floor(seg1) + 1, 1.0)
            marks = np.unique(np.concatenate([[seg0], marks, [seg1]]))
            if len(marks) < 2:
                continue
            xs = np.interp(marks, secs, plan[:, 0])
            ys = np.interp(marks, secs, plan[:, 1])
            times = [start + timedelta(seconds=float(s)) for s in marks]
            points = [{"t": _iso(tt), "x": _r(x), "y": _r(y)} for tt, x, y in zip(times, xs, ys)]
            seg = int((seg0 - first) // ROTATION_S)
            path_id = "path-" + hashlib.sha256(f"{salt}:{t.id}:{seg}".encode()).hexdigest()[:8]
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
                    data={
                        "window": {"start": points[0]["t"], "end": points[-1]["t"]},
                        "location": {"zone": ZONE},
                        "objectClass": "Human",
                        "idValidUntil": _iso(start + timedelta(seconds=float(seg0 + ROTATION_S))),
                        "points": points,
                        "confidence": t.confidence,
                    },
                )
            )
    out.sort(key=lambda r: (r["time"], r["subject"]))
    date = f"{start:%Y%m%d}"
    for n, r in enumerate(out, 1):
        r["id"] = f"sp-{date}-{n:04d}"
    return out


def store_day(scene: Scene, floor: Floor, tracks: list[GlobalTrack], start: datetime, model: dict[str, str],
              salt: str | None = None) -> Day:
    day = Day(layout(scene, floor, start), f"{start:%Y-%m-%d}")
    for r in path_records(tracks, floor, start, scene.fps, model, salt):
        day.add(r)
    return day
