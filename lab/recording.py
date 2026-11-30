"""Record frames, boxes and zone counts to MCAP for replay in Foxglove.

Per camera, /<camera>/image is the left sensor as JPEG and /<camera>/people its boxes
as image annotations, labeled Human (the ONVIF class OISS uses) with the score. When the
scenario has ground truth, /<camera>/ground_truth marks where the tracks put each person
at torso height. /floor/people and /oiss/zone_metrics carry the floor points and each
ZoneMetric record as JSON, so a record can be read next to the frames it came from.

write_layout() saves a Foxglove layout next to the recording, built from the cameras it
saw: every camera with its boxes and ground truth, people per zone against the truth,
the floor plan, and the ZoneMetric records. Import it in Foxglove from the Layouts menu.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import foxglove
import foxglove.layouts as fl
import numpy as np
from foxglove.messages import (
    CircleAnnotation,
    Color,
    CompressedImage,
    ImageAnnotations,
    Point2,
    PointsAnnotation,
    PointsAnnotationType,
    TextAnnotation,
    Timestamp,
)

from .detectors.boxes import Detection

HUMAN = "Human"
GREEN = Color(r=0.2, g=0.85, b=0.4, a=1.0)
AMBER = Color(r=1.0, g=0.7, b=0.1, a=1.0)
SHADE = Color(r=0.0, g=0.0, b=0.0, a=0.6)
WHITE = Color(r=1.0, g=1.0, b=1.0, a=1.0)


class Recorder:
    def __init__(self, path: Path | str, jpeg_quality: int = 80) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.cameras: list[str] = []  # in the order they were first recorded
        self.ctx = foxglove.Context()
        self.writer = foxglove.open_mcap(path, allow_overwrite=True, context=self.ctx)
        self.quality = jpeg_quality
        self._channels: dict[str, foxglove.Channel] = {}

    def _log(self, topic: str, message, when: datetime) -> None:
        ns = int(when.timestamp() * 1e9)
        if topic not in self._channels:
            if isinstance(message, dict):
                self._channels[topic] = foxglove.Channel(topic, message_encoding="json", context=self.ctx)
            else:
                cls = type(message)
                channel_cls = getattr(foxglove.channels, f"{cls.__name__}Channel")
                self._channels[topic] = channel_cls(topic, context=self.ctx)
        self._channels[topic].log(message, log_time=ns)

    def frame(self, camera: str, when: datetime, image: np.ndarray, people: list[Detection], truth_px=None) -> None:
        if camera not in self.cameras:
            self.cameras.append(camera)
        ts = Timestamp.from_datetime(when)
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            self._log(f"/{camera}/image", CompressedImage(timestamp=ts, frame_id=camera, data=jpg.tobytes(), format="jpeg"), when)
        boxes, texts = [], []
        for d in people:
            corners = [Point2(x=d.x1, y=d.y1), Point2(x=d.x2, y=d.y1), Point2(x=d.x2, y=d.y2), Point2(x=d.x1, y=d.y2)]
            boxes.append(
                PointsAnnotation(timestamp=ts, type=PointsAnnotationType.LineLoop, points=corners, outline_color=GREEN, thickness=2)
            )
            texts.append(
                TextAnnotation(
                    timestamp=ts,
                    position=Point2(x=d.x1, y=max(0.0, d.y1 - 4)),
                    text=f"{HUMAN} {d.score:.2f}",
                    font_size=12,
                    text_color=WHITE,
                    background_color=SHADE,
                )
            )
        self._log(f"/{camera}/people", ImageAnnotations(points=boxes, texts=texts), when)
        if truth_px is not None:
            circles = [
                CircleAnnotation(timestamp=ts, position=Point2(x=float(x), y=float(y)), diameter=14, thickness=2, outline_color=AMBER)
                for x, y in truth_px
            ]
            self._log(f"/{camera}/ground_truth", ImageAnnotations(circles=circles), when)

    def json(self, topic: str, when: datetime, message: dict) -> None:
        self._log(topic, message, when)

    def close(self) -> None:
        self.writer.close()

    def write_layout(self, zones: list[tuple[str, str]], floor: tuple[float, float], path: Path | None = None) -> Path:
        """Save review_layout() for this recording's cameras as <recording>.layout.json."""
        path = path or self.path.with_suffix(".layout.json")
        path.write_text(review_layout(self.cameras, zones, floor).to_json() + "\n")
        return path


FLOOR = "/floor/people"
ZONE_METRICS = "/oiss/zone_metrics"
LAB_COLOR, TRUTH_COLOR = "#33d966", "#ffb31a"  # GREEN and AMBER above


def camera_panel(camera: str) -> fl.ImagePanel:
    return fl.ImagePanel(
        title=camera,
        config=fl.ImageConfig(
            image_mode=fl.ImageModeConfig(
                image_topic=f"/{camera}/image",
                annotations={
                    f"/{camera}/people": fl.ImageAnnotationSettings(visible=True),
                    f"/{camera}/ground_truth": fl.ImageAnnotationSettings(visible=True),
                },
            )
        ),
    )


def review_layout(cameras: list[str], zones: list[tuple[str, str]], floor: tuple[float, float]) -> fl.Layout:
    """A Foxglove layout for checking a run against ground truth.

    Left: every camera, green boxes for what the model found and amber circles where the
    ground truth puts each person. Right: people per zone, lab against truth, over time;
    boxes per camera; the current frame on the floor plan; and the ZoneMetric records.
    zones is (id, name) in the order the /floor/people counts list them; floor is the
    floor plan's (width, depth) in meters.
    """
    cols = 3 if len(cameras) > 4 else 2
    rows = [cameras[i : i + cols] for i in range(0, len(cameras), cols)] or [[]]
    grid = fl.SplitContainer(
        direction="column",
        items=[
            fl.SplitItem(
                content=fl.SplitContainer(direction="row", items=[fl.SplitItem(content=camera_panel(c)) for c in row])
            )
            for row in rows
            if row
        ],
    )

    counts = fl.PlotPanel(
        title="People in each zone: lab and ground truth",
        config=fl.PlotConfig(
            paths=[
                series
                for i, (_, name) in enumerate(zones)
                for series in (
                    fl.PlotSeries(value=f"{FLOOR}.counts[{i}].people", label=f"{name}, lab", color=LAB_COLOR),
                    fl.PlotSeries(value=f"{FLOOR}.counts[{i}].truth", label=f"{name}, truth", color=TRUTH_COLOR),
                )
            ],
            min_y_value=0,
            show_legend=True,
        ),
    )
    per_camera = fl.PlotPanel(
        title="Person boxes per camera",
        config=fl.PlotConfig(
            paths=[fl.PlotSeries(value=f"{FLOOR}.cameras[{i}].boxes", label=c) for i, c in enumerate(cameras)],
            min_y_value=0,
            show_legend=True,
        ),
    )
    width, depth = floor
    plan = fl.PlotPanel(
        title="Floor plan now: lab and ground truth (m)",
        config=fl.PlotConfig(
            x_axis_val="currentCustom",
            x_axis_path=fl.PlotXAxisPath(value=f"{FLOOR}.people[:].x", enabled=True),
            paths=[
                fl.PlotSeries(value=f"{FLOOR}.people[:].y", x_value_path=f"{FLOOR}.people[:].x", label="lab", color=LAB_COLOR),
                fl.PlotSeries(value=f"{FLOOR}.truth[:].y", x_value_path=f"{FLOOR}.truth[:].x", label="truth", color=TRUTH_COLOR),
            ],
            min_x_value=0,
            max_x_value=round(width, 2),
            min_y_value=0,
            max_y_value=round(depth, 2),
            show_legend=True,
        ),
    )
    records = fl.RawMessagesPanel(title="ZoneMetric records", config=fl.RawMessagesConfig(topic_path=ZONE_METRICS, expansion="all"))

    side = fl.SplitContainer(
        direction="column",
        items=[fl.SplitItem(content=counts), fl.SplitItem(content=per_camera), fl.SplitItem(content=plan), fl.SplitItem(content=records)],
    )
    return fl.Layout(
        content=fl.SplitContainer(direction="row", items=[fl.SplitItem(proportion=3, content=grid), fl.SplitItem(proportion=1, content=side)])
    )
