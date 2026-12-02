"""Build the lab-tracking StoreLayout from a Perceive scene's calibration.

OISS puts the floor plan's origin at its southwest corner with x east, y north and z up,
in meters. The Perceive world frame is also right-handed with z up, so the lab moves the
origin to the corner of the scene's tracked floor area and keeps the axes: OISS x is
world x minus the area's left edge, OISS y is world y minus its top edge.

Zones come from an exercise's zones/<scene>.zones.json, drawn in OISS floor coordinates.
Without one the store gets a single sales-floor zone over the whole tracked area, which is
all Ex 1 needs; Ex 2 draws the entrance and aisle zones.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from lab.oiss import make_record

from .geometry import Camera, point_in_polygon
from .dataset import Scenario

STORE = "lab-tracking"


@dataclass(frozen=True)
class FloorFrame:
    """World meters <-> OISS floor-plan meters for one scene."""

    left: float
    top: float
    width: float
    depth: float

    @classmethod
    def from_bounds(cls, bounds: tuple[float, float, float, float]) -> "FloorFrame":
        left, top, right, bottom = bounds
        return cls(left, top, right - left, bottom - top)

    def to_plan(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        return xy - [self.left, self.top]

    def contains(self, plan_xy: np.ndarray) -> np.ndarray:
        p = np.asarray(plan_xy, float).reshape(-1, 2)
        return np.isfinite(p).all(axis=1) & (p[:, 0] >= 0) & (p[:, 0] <= self.width) & (p[:, 1] >= 0) & (p[:, 1] <= self.depth)


def default_zones(frame: FloorFrame) -> list[dict]:
    w, d = round(frame.width, 3), round(frame.depth, 3)
    return [
        {
            "id": "sales-floor",
            "name": "Sales floor",
            "kind": "other",
            "polygon": [{"x": 0, "y": 0}, {"x": w, "y": 0}, {"x": w, "y": d}, {"x": 0, "y": d}],
        }
    ]


def load_zones(scene_key: str, frame: FloorFrame, zones_dir: Path | None = None) -> list[dict]:
    path = zones_dir / f"{scene_key}.zones.json" if zones_dir else None
    if path and path.exists():
        return json.loads(path.read_text())["zones"]
    return default_zones(frame)


def camera_entry(cam: Camera, frame: FloorFrame, zones: list[dict]) -> dict:
    """An OISS StoreLayout camera: position, aim, field of view, range and the zones in view."""
    w, h = cam.size
    axis = cam.rays(np.array([[w / 2, h / 2]]))[0]
    edges = cam.rays(np.array([[0, h / 2], [w - 1, h / 2], [w / 2, 0], [w / 2, h - 1]]))
    hfov = math.degrees(math.acos(float(np.clip(edges[0] @ edges[1], -1, 1))))
    vfov = math.degrees(math.acos(float(np.clip(edges[2] @ edges[3], -1, 1))))

    gx, gy = np.meshgrid(np.linspace(0, w - 1, 12), np.linspace(0, h - 1, 9))
    world = cam.to_floor(np.column_stack([gx.ravel(), gy.ravel()]), 0.0)
    plan = frame.to_plan(world)
    seen = plan[frame.contains(plan)]
    pos = frame.to_plan(cam.center[:2])[0]
    covers = [
        z["id"]
        for z in zones
        if any(point_in_polygon(x, y, [(p["x"], p["y"]) for p in z["polygon"]]) for x, y in seen)
    ]
    reach = float(np.max(np.hypot(seen[:, 0] - pos[0], seen[:, 1] - pos[1]))) if len(seen) else 1.0
    entry = {
        "id": camera_id(cam.name),
        "position": {"x": round(float(pos[0]), 3), "y": round(float(pos[1]), 3), "z": round(float(cam.center[2]), 3)},
        "yaw": round(math.degrees(math.atan2(axis[1], axis[0])), 1),
        "pitch": round(math.degrees(math.asin(float(np.clip(axis[2], -1, 1)))), 1),
        "hfov": round(min(hfov, 360.0), 1),
        "vfov": round(min(vfov, 180.0), 1),
        "range": round(max(reach, 0.5), 1),
    }
    if covers:
        entry["covers"] = covers
    return entry


def camera_id(name: str) -> str:
    return name.lower().replace("_", "-")


def layout_record(scenario: Scenario, day_start: datetime, zones_dir: Path | None = None) -> dict:
    frame = FloorFrame.from_bounds(scenario.floor_bounds)
    zones = load_zones(scenario.scene_key, frame, zones_dir)
    return make_record(
        "StoreLayout",
        store=STORE,
        device="layout",
        source_kind="space_planning",
        id=f"map-{STORE}-{scenario.scene_key}-{day_start:%Y-%m-%d}".replace("_", "-"),
        subject=STORE,
        time=day_start,
        data={
            "store": {
                "id": STORE,
                "name": f"Lab tracking store ({scenario.site})",
                "timezone": "America/Los_Angeles",
                "floor": {"width": round(frame.width, 3), "depth": round(frame.depth, 3), "units": "m"},
            },
            "zones": zones,
            "cameras": [camera_entry(c, frame, zones) for c in scenario.cameras],
        },
    )
