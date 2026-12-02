"""Record a run to MCAP for Foxglove: every camera's view with boxes colored by fused track,
and a 3D floor plan with each person as a dot in the same color.

Topics:
  /<camera>/image    the camera's frames, as JPEG, at half size
  /<camera>/people   boxes and track numbers as image annotations
  /floor/plan        the floor and the cameras (once)
  /floor/people      one sphere per tracked person, in the floor-plan frame
  /floor/counts      people tracked and people in the ground truth, as JSON
  /oiss/shopper_paths every ShopperPath record as JSON, at its time

write_layout() saves a Foxglove layout beside the recording, in the app's own layout file
format, as exercises 1 and 2 do: every camera on the left, and on the right the floor in
3D, people tracked against the ground truth, and the ShopperPath records. The same color
means the same person in every view.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import json

import cv2
import foxglove
import numpy as np
from foxglove.messages import (
    Color,
    CompressedImage,
    CubePrimitive,
    ImageAnnotations,
    Point2,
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
    Vector3,
)

from .appearance import read_frames
from .render import color

WHITE = Color(r=1.0, g=1.0, b=1.0, a=1.0)
SHADE = Color(r=0.0, g=0.0, b=0.0, a=0.6)
IDENTITY = Quaternion(x=0, y=0, z=0, w=1)


def _color(n: int) -> Color:
    b, g, r = color(n)
    return Color(r=r / 255, g=g / 255, b=b / 255, a=1.0)


class _Writer:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.ctx = foxglove.Context()
        self.mcap = foxglove.open_mcap(path, allow_overwrite=True, context=self.ctx)
        self.channels: dict[str, foxglove.Channel] = {}

    def log(self, topic: str, message, when: datetime) -> None:
        if topic not in self.channels:
            if isinstance(message, dict):
                self.channels[topic] = foxglove.Channel(topic, message_encoding="json", context=self.ctx)
            else:
                cls = getattr(foxglove.channels, f"{type(message).__name__}Channel")
                self.channels[topic] = cls(topic, context=self.ctx)
        self.channels[topic].log(message, log_time=int(when.timestamp() * 1e9))

    def close(self) -> None:
        self.mcap.close()


def record(result, records: list[dict], start: datetime, path: Path, every: int = 6, scale: float = 0.5) -> Path:
    path = Path(path)
    w = _Writer(path)
    fps = result.scene.fps
    lo, hi = result.frame_range
    owner = {(p.camera, p.tracklet.id): t.id for t in result.tracks for p in t.pieces}
    when = lambda f: start + timedelta(seconds=f / fps)  # noqa: E731

    floor = result.floor
    plan = [
        SceneEntity(
            frame_id="floor",
            id="floor",
            cubes=[CubePrimitive(pose=Pose(position=Vector3(x=floor.width / 2, y=floor.depth / 2, z=-0.01), orientation=IDENTITY),
                                 size=Vector3(x=floor.width, y=floor.depth, z=0.02), color=Color(r=0.85, g=0.85, b=0.85, a=1))],
        )
    ]
    for c in result.scene.cameras:
        x, y = floor.to_plan(np.array(c.pose.position[:2]))[0]
        pos = Vector3(x=float(x), y=float(y), z=float(max(0.0, c.pose.position[2])))
        plan.append(
            SceneEntity(
                frame_id="floor",
                id=c.oiss_id,
                spheres=[SpherePrimitive(pose=Pose(position=pos, orientation=IDENTITY), size=Vector3(x=0.3, y=0.3, z=0.3), color=Color(r=0.1, g=0.3, b=0.6, a=1))],
                texts=[TextPrimitive(pose=Pose(position=pos, orientation=IDENTITY), billboard=True, font_size=14, scale_invariant=True, color=WHITE, text=c.oiss_id)],
            )
        )
    w.log("/floor/plan", SceneUpdate(entities=plan), when(lo))

    wanted = set(range(lo, hi, every))
    truth_at = None
    if result.scene.truth is not None:  # people in the ground truth, per frame, for these cameras
        truth_at = {}
        for f, pid in result.scene.truth[:, [2, 1]].astype(int):
            if f in wanted:
                truth_at.setdefault(int(f), set()).add(int(pid))
    for f in sorted(wanted):
        ents = []
        for t in result.tracks:
            k = np.searchsorted(t.frames, f)
            if k < len(t.frames) and t.frames[k] == f:
                x, y = floor.to_plan(t.xy[k])[0]
                ents.append(
                    SceneEntity(
                        frame_id="floor",
                        id=f"person-{t.id}",
                        lifetime=None,
                        spheres=[SpherePrimitive(pose=Pose(position=Vector3(x=float(x), y=float(y), z=0.9), orientation=IDENTITY),
                                                 size=Vector3(x=0.5, y=0.5, z=1.7), color=_color(t.id))],
                    )
                )
        w.log("/floor/people", SceneUpdate(entities=ents), when(f))
        counts = {"people": len(ents)}
        if truth_at is not None:
            counts["truth"] = len(truth_at.get(f, ()))
        w.log("/floor/counts", counts, when(f))

    for c in result.scene.cameras:
        boxes_at: dict[int, list[tuple[int, np.ndarray]]] = {}
        for p in result.pieces:
            if p.camera != c.id:
                continue
            gid = owner.get((p.camera, p.tracklet.id))
            if gid is None:
                continue
            for fr, b in zip(*p.tracklet.arrays()):
                if int(fr) in wanted:
                    boxes_at.setdefault(int(fr), []).append((gid, b))
        for f, image in read_frames(c.video, wanted):
            ts = Timestamp.from_datetime(when(f))
            small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                w.log(f"/{c.oiss_id}/image", CompressedImage(timestamp=ts, frame_id=c.oiss_id, data=jpg.tobytes(), format="jpeg"), when(f))
            lines, texts = [], []
            for gid, (x, y, bw, bh) in boxes_at.get(f, []):
                x, y, bw, bh = x * scale, y * scale, bw * scale, bh * scale
                corners = [Point2(x=x, y=y), Point2(x=x + bw, y=y), Point2(x=x + bw, y=y + bh), Point2(x=x, y=y + bh)]
                lines.append(PointsAnnotation(timestamp=ts, type=PointsAnnotationType.LineLoop, points=corners, outline_color=_color(gid), thickness=2))
                texts.append(TextAnnotation(timestamp=ts, position=Point2(x=x, y=max(0.0, y - 4)), text=str(gid), font_size=12, text_color=WHITE, background_color=SHADE))
            w.log(f"/{c.oiss_id}/people", ImageAnnotations(points=lines, texts=texts), when(f))

    for r in records:
        w.log("/oiss/shopper_paths", r, datetime.fromisoformat(r["time"]))
    w.close()
    return path


def write_layout(cameras: list[str], floor_width: float, floor_depth: float, path: Path) -> Path:
    """Save a Foxglove layout for this recording, in the file format the app's Layouts menu
    imports: the cameras on the left, and on the right the floor in 3D, people tracked
    against the ground truth over time, and the ShopperPath records."""
    from lab.recording import _plot, _split

    config: dict[str, dict] = {}

    def panel(kind: str, key: str, cfg: dict) -> str:
        pid = f"{kind}!{key}"
        config[pid] = cfg
        return pid

    images = [
        panel("Image", f"cam{i}", {
            "foxglovePanelTitle": c,
            "imageMode": {"imageTopic": f"/{c}/image", "annotations": {f"/{c}/people": {"visible": True}}},
        })
        for i, c in enumerate(cameras)
    ]
    cols = 3 if len(cameras) > 4 else 2
    rows = [_split("row", images[i : i + cols]) for i in range(0, len(images), cols)]
    floor = panel("3D", "floor", {
        "foxglovePanelTitle": "Floor plan: one color per person",
        "followMode": "follow-none",
        "followTf": "floor",
        "scene": {},
        "cameraState": {
            "perspective": True,
            "distance": round(1.4 * max(floor_width, floor_depth, 1.0), 1),
            "phi": 35,
            "thetaOffset": 0,
            "targetOffset": [round(floor_width / 2, 2), round(floor_depth / 2, 2), 0],
            "target": [0, 0, 0],
            "targetOrientation": [0, 0, 0, 1],
            "fovy": 45,
            "near": 0.5,
            "far": 5000,
        },
        "topics": {"/floor/plan": {"visible": True}, "/floor/people": {"visible": True}},
        "layers": {"grid": {"layerId": "foxglove.Grid", "visible": False}},
    })
    counts = panel("Plot", "people", _plot("People: tracked and in the ground truth", [
        {"value": "/floor/counts.people", "label": "tracked", "color": "#33d966"},
        {"value": "/floor/counts.truth", "label": "ground truth", "color": "#ffb31a"},
    ]))
    raw = {"diffEnabled": False, "diffMethod": "custom", "diffTopicPath": "", "showFullMessageForDiff": False, "expansion": "all"}
    records = panel("RawMessages", "paths", {**raw, "topicPath": "/oiss/shopper_paths", "foxglovePanelTitle": "ShopperPath records"})
    side = _split("column", [floor, counts, records], first_share=50)
    grid = _split("column", rows) if rows else images
    layout = {
        "configById": config,
        "globalVariables": {},
        "userNodes": {},
        "playbackConfig": {"speed": 1},
        "layout": {"direction": "row", "first": grid, "second": side, "splitPercentage": 60},
    }
    path = Path(path)
    path.write_text(json.dumps(layout, indent=2) + "\n")
    return path
