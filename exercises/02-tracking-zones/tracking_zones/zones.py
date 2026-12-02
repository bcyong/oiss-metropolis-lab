"""Zones, the entrance line and checkout queues for a lab store, drawn once in meters.

Everything is drawn on the OISS floor plan (origin at the southwest corner, x east, y north,
meters) in this exercise's zones/<scene>.zones.json. Its zones part is in the same form as
exercise 1's zones file, so either exercise can use it:

    {
      "zones": [ ...StoreLayout zones: id, name, kind, polygon... ],
      "lines": [
        {"id": "front-door", "zone": "entrance",
         "from": {"x": 0, "y": 6}, "to": {"x": 0, "y": 2}}
      ],
      "queues": [
        {"zone": "front-end", "service": [ ...polygon where a cashier serves... ],
         "minSeconds": 5}
      ]
    }

- zones go into the StoreLayout as they are; lab.perceive.store reads only this key.
- A line counts the zone's traffic as shoppers crossing it into the store, instead of
  shoppers stepping into the zone's polygon. "In" is the left side of from -> to, so walking
  from "from" to "to" the store is on your left.
- A queue turns a zone into a checkout line. Someone in the zone, outside the service area,
  who has been there minSeconds is in line; their wait runs until they reach the service
  area, or until they leave the zone when there is none.

Drawing the same polygons once in floor meters, and projecting them into each camera
with its calibration, is how the Metropolis analytics microservices define regions of
interest and tripwires for many cameras at once.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lab.perceive.store import FloorFrame, default_zones

ZONES_DIR = Path(__file__).resolve().parents[1] / "zones"


@dataclass(frozen=True)
class Line:
    id: str
    zone: str
    a: tuple[float, float]
    b: tuple[float, float]

    def side(self, xy: np.ndarray) -> np.ndarray:
        """> 0 on the in side (left of a -> b), < 0 outside, per point (N, 2)."""
        xy = np.atleast_2d(xy)
        ax, ay = self.a
        bx, by = self.b
        return (bx - ax) * (xy[:, 1] - ay) - (by - ay) * (xy[:, 0] - ax)

    def crossings(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For a path (N, 2), the step indexes i (from point i to i + 1) that cross the
        segment inward, and those that cross it outward."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        if len(xy) < 2:
            return np.zeros(0, int), np.zeros(0, int)
        s = self.side(xy)
        p, q = xy[:-1], xy[1:]
        a, b = np.array(self.a), np.array(self.b)
        # The step must also cross the segment itself, not just the infinite line.
        d = b - a
        e = q - p
        denom = e[:, 0] * d[1] - e[:, 1] * d[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = ((a[0] - p[:, 0]) * d[1] - (a[1] - p[:, 1]) * d[0]) / denom  # along the step
            v = ((a[0] - p[:, 0]) * e[:, 1] - (a[1] - p[:, 1]) * e[:, 0]) / denom  # along the line
        hit = (denom != 0) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        inward = np.nonzero(hit & (s[:-1] <= 0) & (s[1:] > 0))[0]
        outward = np.nonzero(hit & (s[:-1] > 0) & (s[1:] <= 0))[0]
        return inward, outward


@dataclass(frozen=True)
class Queue:
    zone: str
    service: tuple[tuple[float, float], ...] | None
    min_seconds: float


@dataclass(frozen=True)
class StoreZones:
    zones: list[dict]
    lines: list[Line]
    queues: list[Queue]

    def polygon(self, zone_id: str) -> np.ndarray:
        for z in self.zones:
            if z["id"] == zone_id:
                return np.array([(p["x"], p["y"]) for p in z["polygon"]], float)
        raise KeyError(zone_id)

    def line_for(self, zone_id: str) -> Line | None:
        return next((ln for ln in self.lines if ln.zone == zone_id), None)

    def queue_for(self, zone_id: str) -> Queue | None:
        return next((q for q in self.queues if q.zone == zone_id), None)

    @classmethod
    def from_json(cls, root: dict) -> "StoreZones":
        zones = root["zones"]
        ids = {z["id"] for z in zones}
        lines = []
        for ln in root.get("lines", []):
            if ln["zone"] not in ids:
                raise ValueError(f"line {ln['id']} names zone {ln['zone']!r}, which the zones list doesn't have")
            lines.append(Line(ln["id"], ln["zone"], (ln["from"]["x"], ln["from"]["y"]), (ln["to"]["x"], ln["to"]["y"])))
        queues = []
        for q in root.get("queues", []):
            if q["zone"] not in ids:
                raise ValueError(f"a queue names zone {q['zone']!r}, which the zones list doesn't have")
            service = tuple((p["x"], p["y"]) for p in q["service"]) if q.get("service") else None
            queues.append(Queue(q["zone"], service, float(q.get("minSeconds", 5.0))))
        return cls(zones, lines, queues)


def zones_path(scene_key: str, zones_dir: Path = ZONES_DIR) -> Path:
    return zones_dir / f"{scene_key}.zones.json"


def load(scene_key: str, frame: FloorFrame, zones_dir: Path = ZONES_DIR) -> StoreZones:
    path = zones_path(scene_key, zones_dir)
    if path.exists():
        return StoreZones.from_json(json.loads(path.read_text()))
    return StoreZones(default_zones(frame), [], [])


def inside(polygon: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon for many points at once, (N, 2) -> (N,) bool."""
    xy = np.atleast_2d(np.asarray(xy, float))
    x, y = xy[:, 0], xy[:, 1]
    result = np.zeros(len(xy), bool)
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        crosses = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
        result ^= crosses & (x < xin)
    return result & np.isfinite(xy).all(axis=1)
