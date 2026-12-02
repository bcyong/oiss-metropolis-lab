"""Record tracks, zones and the heatmap to MCAP for replay in Foxglove.

Builds on the lab's shared recorder (lab.recording), with the same per-camera topics as
exercise 1 where they mean the same thing. Per camera:
  /<camera>/image         the left sensor frame
  /<camera>/tracks        tracked person boxes, labeled Human with the track id, one color per id
  /<camera>/zones         the zones and entrance line, drawn once in floor meters and projected
                          into this camera through its calibration
  /<camera>/ground_truth  where the ground truth puts each shopper, as amber circles
  /<camera>/ignore        ignore zones in gray, with --ignore
On the floor plan (frame "floor", meters, the OISS origin), for the 3D panel:
  /floor/scene        zone outlines, the entrance line, and each tracked shopper as a
                      cylinder with its id; shoppers in a checkout line turn amber
  /floor/truth        the ground-truth shoppers, as small gray spheres, when there is truth
  /floor/heatmap      seconds of presence per 25 cm cell so far, as a Foxglove Grid
And as JSON, for the Plot and Raw Message panels:
  /analytics/zones    a list with each zone's occupancy, traffic so far and queue length every
                      frame, and the ground truth's occupancy and queue length beside them
  /oiss/zone_metrics  each ZoneMetric record at its window's end
Track ids stay in this file on your disk. None of them goes into an OISS record.

write_analytics_layout() saves a Foxglove layout beside the recording, in the app's own
layout file format like exercise 1's, to import from the Layouts menu.
"""

from __future__ import annotations

import colorsys
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from foxglove.messages import (
    CircleAnnotation,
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
from lab.recording import TRUTH_COLOR, Recorder, _plot, _split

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
    def frame_tracks(
        self,
        camera: str,
        when: datetime,
        image: np.ndarray,
        tracks: list[tuple[int, np.ndarray, float]],
        outlines,
        *,
        truth_px=None,
        ignore_zones=None,
        dropped: int = 0,
    ) -> None:
        """tracks: (track id, x1 y1 x2 y2, score) for this camera; truth_px: the ground truth's
        shoppers in this camera's pixels; ignore_zones: (x1, y1, x2, y2) boxes, if any, and
        dropped how many person boxes they took out of this frame."""
        if camera not in self.cameras:
            self.cameras.append(camera)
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
        if truth_px is not None:
            circles = [
                CircleAnnotation(timestamp=ts, position=Point2(x=float(x), y=float(y)), diameter=14, thickness=2, outline_color=AMBER)
                for x, y in truth_px
            ]
            self._log(f"/{camera}/ground_truth", ImageAnnotations(circles=circles), when)
        if ignore_zones:
            outlines_, labels = [], []
            for x1, y1, x2, y2 in ignore_zones:
                corners = [Point2(x=x1, y=y1), Point2(x=x2, y=y1), Point2(x=x2, y=y2), Point2(x=x1, y=y2)]
                outlines_.append(PointsAnnotation(timestamp=ts, type=PointsAnnotationType.LineLoop, points=corners, outline_color=GRAY, thickness=2))
                labels.append(
                    TextAnnotation(
                        timestamp=ts,
                        position=Point2(x=x1, y=min(float(image.shape[0]) - 4, y2 + 14)),
                        text=f"Ignored ({dropped} dropped)" if dropped else "Ignored",
                        font_size=12,
                        text_color=WHITE,
                        background_color=SHADE,
                    )
                )
            self._log(f"/{camera}/ignore", ImageAnnotations(points=outlines_, texts=labels), when)

    def write_analytics_layout(self, zones: StoreZones, path: Path | None = None) -> Path:
        """Save analytics_layout() for this recording's cameras as <recording>.layout.json."""
        path = path or self.path.with_suffix(".layout.json")
        layout = analytics_layout(self.cameras, [(z["id"], z.get("name", z["id"])) for z in zones.zones], {q.zone for q in zones.queues})
        path.write_text(json.dumps(layout, indent=2) + "\n")
        return path

    def floor(self, when: datetime, zones: StoreZones, state: dict, truth: np.ndarray | None = None, truth_zones: dict | None = None) -> None:
        """state: ZoneAnalytics.frame_state for the lab's tracks; truth and truth_zones: the
        ground truth's shoppers and its frame_state zones, when there is ground truth."""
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
        self._log("/analytics/zones", zone_message(zones, state["zones"], truth_zones), when)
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


ANALYTICS = "/analytics/zones"


def zone_message(zones: StoreZones, lab: dict, truth: dict | None) -> dict:
    """/analytics/zones: one entry per zone, in the zones file's order, so a Plot panel can
    address it by index (zone ids have hyphens, which a message path can't name)."""
    rows = []
    for z in zones.zones:
        row = {"id": z["id"], **lab.get(z["id"], {})}
        if truth is not None:
            t = truth.get(z["id"], {})
            row["truthOccupancy"] = t.get("occupancy", 0)
            if "queueLength" in t:
                row["truthQueueLength"] = t["queueLength"]
        rows.append(row)
    return {"zones": rows}


def analytics_layout(cameras: list[str], zones: list[tuple[str, str]], queues: set[str]) -> dict:
    """A Foxglove layout for exercise 2's recording, in the same file format as exercise 1's
    (lab.recording.review_layout). Left: every camera with its tracks, projected zones,
    ground truth and ignore zones. Right: the floor in 3D with the shoppers, zones and
    heatmap; people in each zone, lab against truth; queue length for each checkout line;
    and the ZoneMetric records. zones is (id, name) in the zones file's order, and queues
    the ids of the zones that are checkout lines."""
    config: dict[str, dict] = {}

    def panel(kind: str, key: str, cfg: dict) -> str:
        pid = f"{kind}!{key}"
        config[pid] = cfg
        return pid

    images = [
        panel(
            "Image",
            f"cam{i}",
            {
                "foxglovePanelTitle": c,
                "imageMode": {
                    "imageTopic": f"/{c}/image",
                    "annotations": {
                        f"/{c}/tracks": {"visible": True},
                        f"/{c}/zones": {"visible": True},
                        f"/{c}/ground_truth": {"visible": True},
                        f"/{c}/ignore": {"visible": True},
                    },
                },
            },
        )
        for i, c in enumerate(cameras)
    ]
    cols = 3 if len(cameras) > 4 else 2
    rows = [_split("row", images[i : i + cols]) for i in range(0, len(images), cols)]

    floor = panel(
        "3D",
        "floor",
        {
            "foxglovePanelTitle": "Floor: shoppers, zones and heatmap",
            "followTf": FLOOR,
            "topics": {
                "/floor/scene": {"visible": True},
                "/floor/truth": {"visible": True},
                "/floor/heatmap": {"visible": True},
            },
        },
    )
    lab_color = "#33d966"
    occupancy = panel(
        "Plot",
        "zones",
        _plot(
            "People in each zone: lab and ground truth",
            [
                series
                for i, (_, name) in enumerate(zones)
                for series in (
                    {"value": f"{ANALYTICS}.zones[{i}].occupancy", "label": f"{name}, lab", "color": lab_color},
                    {"value": f"{ANALYTICS}.zones[{i}].truthOccupancy", "label": f"{name}, truth", "color": TRUTH_COLOR},
                )
            ],
        ),
    )
    side = [floor, occupancy]
    lines = [
        series
        for i, (zid, name) in enumerate(zones)
        if zid in queues
        for series in (
            {"value": f"{ANALYTICS}.zones[{i}].queueLength", "label": f"{name}, lab", "color": lab_color},
            {"value": f"{ANALYTICS}.zones[{i}].truthQueueLength", "label": f"{name}, truth", "color": TRUTH_COLOR},
        )
    ]
    if lines:
        side.append(panel("Plot", "queues", _plot("People in line: lab and ground truth", lines)))
    raw = {"diffEnabled": False, "diffMethod": "custom", "diffTopicPath": "", "showFullMessageForDiff": False, "expansion": "all"}
    side.append(panel("RawMessages", "zonemetrics", {**raw, "topicPath": "/oiss/zone_metrics", "foxglovePanelTitle": "ZoneMetric records"}))

    grid = _split("column", rows) if rows else floor
    return {
        "configById": config,
        "globalVariables": {},
        "userNodes": {},
        "playbackConfig": {"speed": 1},
        "layout": {"direction": "row", "first": grid, "second": _split("column", side), "splitPercentage": 60},
    }
