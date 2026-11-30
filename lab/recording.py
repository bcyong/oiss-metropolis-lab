"""Record frames, boxes and zone counts to MCAP for replay in Foxglove.

Per camera, /<camera>/image is the left sensor as JPEG and /<camera>/people its boxes
as image annotations, labeled Human (the ONVIF class OISS uses) with the score. When the
scenario has ground truth, /<camera>/ground_truth marks where the tracks put each person
at torso height. /floor/people and /oiss/zone_metrics carry the floor points and each
ZoneMetric record as JSON, so a record can be read next to the frames it came from.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import foxglove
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
