"""Record tracks, zones and the heatmap to MCAP for replay in Foxglove.

Builds on the lab's shared recorder (lab.recording). Per camera:
  /<camera>/image     the left sensor frame
  /<camera>/tracks    tracked person boxes, labeled Human with the track id, one color per id
  /<camera>/zones     the zones and entrance line, drawn once in floor meters and projected
                      into this camera through its calibration
On the floor plan (frame "floor", meters, the OISS origin), for the 3D panel:
  /floor/scene        zone outlines, the entrance line, and each tracked shopper as a
                      cylinder with its id; shoppers in a checkout line turn amber
  /floor/truth        the ground-truth shoppers, as small gray spheres, when there is truth
  /floor/heatmap      seconds of presence per 25 cm cell so far, as a Foxglove Grid
And as JSON, for the Plot and Raw Message panels:
  /analytics/zones    per zone: occupancy, traffic so far and queue length, every frame
  /oiss/zone_metrics  each ZoneMetric record at its window's end
Track ids stay in this file on your disk. None of them goes into an OISS record.
"""

from __future__ import annotations

import colorsys
from datetime import datetime

import cv2
import numpy as np
from foxglove.messages import (
    Color,
    CylinderPrimitive,
    Grid,
    ImageAnnotations,
    LinePrimitive,
    LinePrimitiveLineType,
    PackedElementField,
    PackedElementFieldNumericType,
    Point2,
    Point3,
    PointsAnnotation,
    PointsAnnotationType,
    Pose,
    Quaternion,
    SceneEntity,
    SceneUpdate,
    SpherePrimitive,
    TextAnnotation,
    TextPrimitive,
    Timestamp,
    Vector2,
    Vector3,
)
from foxglove.messages import CompressedImage

from lab.perceive.geometry import Camera
from lab.recording import Recorder

from .zones import StoreZones

FLOOR = "floor"
IDENTITY = Quaternion(x=0, y=0, z=0, w=1)
ZONE_BLUE = Color(r=0.2, g=0.55, b=0.95, a=1.0)
LINE_RED = Color(r=0.9, g=0.2, b=0.2, a=1.0)
SERVICE = Color(r=0.95, g=0.6, b=0.1, a=1.0)
AMBER = Color(r=1.0, g=0.7, b=0.1, a=1.0)
GRAY = Color(r=0.6, g=0.6, b=0.6, a=0.9)
WHITE = Color(r=1.0, g=1.0, b=1.0, a=1.0)
SHADE = Color(r=0.0, g=0.0, b=0.0, a=0.6)


def id_color(track_id: int, alpha: float = 1.0) -> Color:
    h = (track_id * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
    return Color(r=r, g=g, b=b, a=alpha)


def projected_outlines(cam: Camera, zones: StoreZones, to_world, steps: int = 12) -> list[list[tuple[float, float]]]:
    """Zone polygons and lines in pixels, split wherever they leave the image."""
    shapes = [np.array([(p["x"], p["y"]) for p in z["polygon"]] + [(z["polygon"][0]["x"], z["polygon"][0]["y"])]) for z in zones.zones]
    shapes += [np.array([ln.a, ln.b]) for ln in zones.lines]
    out = []
    for shape in shapes:
        pts = []
        for a, b in zip(shape[:-1], shape[1:]):
            for t in np.linspace(0, 1, steps, endpoint=False):
                pts.append(a + (b - a) * t)
        pts.append(shape[-1])
        world = to_world(np.array(pts))
        px = cam.project(np.column_stack([world, np.zeros(len(world))]))
        ok = cam.in_image(px)
        run: list[tuple[float, float]] = []
        for p, good in zip(px, ok):
            if good:
                run.append((float(p[0]), float(p[1])))
            elif run:
                if len(run) > 1:
                    out.append(run)
                run = []
        if len(run) > 1:
            out.append(run)
    return out


class AnalyticsRecorder(Recorder):
    def frame_tracks(self, camera: str, when: datetime, image: np.ndarray, tracks: list[tuple[int, np.ndarray, float]], outlines) -> None:
        """tracks: (track id, x1 y1 x2 y2, score) for this camera."""
        ts = Timestamp.from_datetime(when)
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            self._log(f"/{camera}/image", CompressedImage(timestamp=ts, frame_id=camera, data=jpg.tobytes(), format="jpeg"), when)
        boxes, texts = [], []
        for tid, (x1, y1, x2, y2), s in tracks:
            col = id_color(tid)
            corners = [Point2(x=x1, y=y1), Point2(x=x2, y=y1), Point2(x=x2, y=y2), Point2(x=x1, y=y2)]
            boxes.append(PointsAnnotation(timestamp=ts, type=PointsAnnotationType.LineLoop, points=corners, outline_color=col, thickness=2))
            texts.append(TextAnnotation(timestamp=ts, position=Point2(x=x1, y=max(0.0, y1 - 4)), text=f"Human #{tid} {s:.2f}", font_size=12, text_color=WHITE, background_color=SHADE))
        self._log(f"/{camera}/tracks", ImageAnnotations(points=boxes, texts=texts), when)
        lines = [
            PointsAnnotation(timestamp=ts, type=PointsAnnotationType.LineStrip, points=[Point2(x=x, y=y) for x, y in run], outline_color=ZONE_BLUE, thickness=2)
            for run in outlines
        ]
        self._log(f"/{camera}/zones", ImageAnnotations(points=lines), when)

    def floor(self, when: datetime, zones: StoreZones, state: dict, truth: np.ndarray | None = None) -> None:
        ts = Timestamp.from_datetime(when)
        lines, labels = [], []
        for z in zones.zones:
            pts = [Point3(x=p["x"], y=p["y"], z=0.02) for p in z["polygon"]]
            lines.append(LinePrimitive(type=LinePrimitiveLineType.LineLoop, thickness=3, scale_invariant=True, points=pts, color=ZONE_BLUE))
            cx = float(np.mean([p["x"] for p in z["polygon"]]))
            cy = float(np.mean([p["y"] for p in z["polygon"]]))
            info = state["zones"].get(z["id"], {})
            text = f"{z['id']}  {info.get('occupancy', 0)} now, {info.get('trafficSoFar', 0)} in"
            if "queueLength" in info:
                text += f", {info['queueLength']} in line"
            labels.append(TextPrimitive(pose=Pose(position=Vector3(x=cx, y=cy, z=0.05), orientation=IDENTITY), billboard=True, font_size=14, scale_invariant=True, color=WHITE, text=text))
        for q in zones.queues:
            if q.service:
                lines.append(LinePrimitive(type=LinePrimitiveLineType.LineLoop, thickness=3, scale_invariant=True, points=[Point3(x=x, y=y, z=0.03) for x, y in q.service], color=SERVICE))
        for ln in zones.lines:
            lines.append(LinePrimitive(type=LinePrimitiveLineType.LineStrip, thickness=6, scale_invariant=True, points=[Point3(x=ln.a[0], y=ln.a[1], z=0.04), Point3(x=ln.b[0], y=ln.b[1], z=0.04)], color=LINE_RED))

        cylinders, names = [], []
        for p in state["people"]:
            col = AMBER if p["inLine"] else id_color(p["track"], 0.85)
            cylinders.append(CylinderPrimitive(pose=Pose(position=Vector3(x=p["x"], y=p["y"], z=0.85), orientation=IDENTITY), size=Vector3(x=0.45, y=0.45, z=1.7), bottom_scale=1, top_scale=1, color=col))
            names.append(TextPrimitive(pose=Pose(position=Vector3(x=p["x"], y=p["y"], z=1.95), orientation=IDENTITY), billboard=True, font_size=12, scale_invariant=True, color=WHITE, text=f"#{p['track']}"))
        entities = [
            SceneEntity(timestamp=ts, frame_id=FLOOR, id="zones", lines=lines, texts=labels),
            SceneEntity(timestamp=ts, frame_id=FLOOR, id="shoppers", cylinders=cylinders, texts=names),
        ]
        self._log("/floor/scene", SceneUpdate(entities=entities), when)
        self._log("/analytics/zones", state["zones"], when)
        if truth is not None:
            spheres = [SpherePrimitive(pose=Pose(position=Vector3(x=float(x), y=float(y), z=0.1), orientation=IDENTITY), size=Vector3(x=0.25, y=0.25, z=0.25), color=GRAY) for x, y in truth if np.isfinite(x)]
            self._log("/floor/truth", SceneUpdate(entities=[SceneEntity(timestamp=ts, frame_id=FLOOR, id="truth", spheres=spheres)]), when)

    def heatmap(self, when: datetime, grid: np.ndarray, cell: float) -> None:
        rows, cols = grid.shape
        data = np.ascontiguousarray(grid.astype("<f4")).tobytes()
        self._log(
            "/floor/heatmap",
            Grid(
                timestamp=Timestamp.from_datetime(when),
                frame_id=FLOOR,
                pose=Pose(position=Vector3(x=0, y=0, z=0.01), orientation=IDENTITY),
                column_count=cols,
                cell_size=Vector2(x=cell, y=cell),
                row_stride=cols * 4,
                cell_stride=4,
                fields=[PackedElementField(name="seconds", offset=0, type=PackedElementFieldNumericType.Float32)],
                data=data,
            ),
            when,
        )
