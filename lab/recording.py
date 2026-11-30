"""Record frames, boxes and zone counts to MCAP for replay in Foxglove.

Per camera, /<camera>/image is the left sensor as JPEG and /<camera>/people its boxes
as image annotations, labeled Human (the ONVIF class OISS uses) with the score. When the
scenario has ground truth, /<camera>/ground_truth marks where the tracks put each person
at torso height. With ignore zones, /<camera>/ignore outlines each zone in gray and labels
how many boxes it dropped that frame. /floor/people and /oiss/zone_metrics carry the floor points and each
ZoneMetric record as JSON, so a record can be read next to the frames it came from.

write_layout() saves a Foxglove layout next to the recording, built from the cameras it
saw: every camera with its boxes and ground truth, people per zone against the truth,
boxes per camera, and the floor and ZoneMetric messages. It's in the app's own layout
file format (the SDK's foxglove.layouts is for its embedded viewer), so import it from
the Layouts menu.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import foxglove
import json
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
GRAY = Color(r=0.75, g=0.75, b=0.75, a=0.9)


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

    def frame(
        self,
        camera: str,
        when: datetime,
        image: np.ndarray,
        people: list[Detection],
        truth_px=None,
        ignore_zones=None,
        dropped: int = 0,
    ) -> None:
        """ignore_zones: boxes (x1, y1, x2, y2) for this camera's ignore zones, if any;
        dropped: how many person boxes they took out of this frame."""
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
        if ignore_zones:
            outlines, labels = [], []
            for x1, y1, x2, y2 in ignore_zones:
                corners = [Point2(x=x1, y=y1), Point2(x=x2, y=y1), Point2(x=x2, y=y2), Point2(x=x1, y=y2)]
                outlines.append(
                    PointsAnnotation(timestamp=ts, type=PointsAnnotationType.LineLoop, points=corners, outline_color=GRAY, thickness=2)
                )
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
            self._log(f"/{camera}/ignore", ImageAnnotations(points=outlines, texts=labels), when)

    def json(self, topic: str, when: datetime, message: dict) -> None:
        self._log(topic, message, when)

    def close(self) -> None:
        self.writer.close()

    def write_layout(self, zones: list[tuple[str, str]], path: Path | None = None) -> Path:
        """Save review_layout() for this recording's cameras as <recording>.layout.json."""
        path = path or self.path.with_suffix(".layout.json")
        path.write_text(json.dumps(review_layout(self.cameras, zones), indent=2) + "\n")
        return path


FLOOR = "/floor/people"
ZONE_METRICS = "/oiss/zone_metrics"
LAB_COLOR, TRUTH_COLOR = "#33d966", "#ffb31a"  # GREEN and AMBER above


def _split(direction: str, nodes: list, first_share: float | None = None):
    """A react-mosaic tree, the app's layout format: nested pairs split evenly."""
    if len(nodes) == 1:
        return nodes[0]
    half = len(nodes) // 2
    share = first_share if first_share is not None else 100 * half / len(nodes)
    return {
        "direction": direction,
        "first": _split(direction, nodes[:half]),
        "second": _split(direction, nodes[half:]),
        "splitPercentage": round(share, 2),
    }


def _plot(title: str, paths: list[dict]) -> dict:
    return {
        "foxglovePanelTitle": title,
        "paths": [{"enabled": True, "timestampMethod": "receiveTime", **p} for p in paths],
        "minYValue": 0,
        "showLegend": True,
        "legendDisplay": "floating",
        "xAxisVal": "timestamp",
        "isSynced": True,
    }


def review_layout(cameras: list[str], zones: list[tuple[str, str]]) -> dict:
    """A Foxglove layout, in the file format the app's Layouts menu imports and exports.

    Left: every camera, green boxes for what the model found, amber circles where the
    ground truth puts each person and gray outlines for ignore zones, if the run had any. Right: people per zone, lab against truth, over time;
    person boxes per camera; the current /floor/people message; and the ZoneMetric
    records. zones is (id, name) in the order /floor/people lists its counts.
    """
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
                        f"/{c}/people": {"visible": True},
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

    counts = panel(
        "Plot",
        "zones",
        _plot(
            "People in each zone: lab and ground truth",
            [
                series
                for i, (_, name) in enumerate(zones)
                for series in (
                    {"value": f"{FLOOR}.counts[{i}].people", "label": f"{name}, lab", "color": LAB_COLOR},
                    {"value": f"{FLOOR}.counts[{i}].truth", "label": f"{name}, truth", "color": TRUTH_COLOR},
                )
            ],
        ),
    )
    per_camera = panel(
        "Plot",
        "cameras",
        _plot("Person boxes per camera", [{"value": f"{FLOOR}.cameras[{i}].boxes", "label": c} for i, c in enumerate(cameras)]),
    )
    raw = {"diffEnabled": False, "diffMethod": "custom", "diffTopicPath": "", "showFullMessageForDiff": False, "expansion": "all"}
    floor = panel("RawMessages", "floor", {**raw, "topicPath": FLOOR, "foxglovePanelTitle": "Floor: people, counts, truth"})
    records = panel("RawMessages", "zonemetrics", {**raw, "topicPath": ZONE_METRICS, "foxglovePanelTitle": "ZoneMetric records"})

    side = _split("column", [counts, per_camera, floor, records])
    grid = _split("column", rows) if rows else images
    return {
        "configById": config,
        "globalVariables": {},
        "userNodes": {},
        "playbackConfig": {"speed": 1},
        "layout": {"direction": "row", "first": grid, "second": side, "splitPercentage": 72},
    }
