"""Record each shelf look to MCAP for replay in Foxglove.

Per shelf camera: /<camera>/image is the photo as JPEG, /<camera>/products the detected
products, and /<camera>/facings each planogram facing outlined in its status color with
its fill level. /oiss/shelf_observations carries each ShelfObservation as JSON, so a record
can be read beside the photo it came from. write_layout saves a Foxglove layout to go with it.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import foxglove
import numpy as np
from foxglove.messages import (
    Color,
    CompressedImage,
    ImageAnnotations,
    Point2,
    PointsAnnotation,
    PointsAnnotationType,
    TextAnnotation,
    Timestamp,
)

from .annotate import color_for
from .boxes import Box
from .compliance import Read
from .planogram import Fixture

WHITE = Color(r=1.0, g=1.0, b=1.0, a=1.0)
SHADE = Color(r=0.0, g=0.0, b=0.0, a=0.6)
PRODUCT_COLOR = Color(r=0.3, g=0.7, b=1.0, a=1.0)


def _bgr(c: tuple[int, int, int]) -> Color:
    b, g, r = c
    return Color(r=r / 255, g=g / 255, b=b / 255, a=1.0)


def _loop(b: Box, ts: Timestamp, color: Color, thickness: float) -> PointsAnnotation:
    pts = [Point2(x=b.x1, y=b.y1), Point2(x=b.x2, y=b.y1), Point2(x=b.x2, y=b.y2), Point2(x=b.x1, y=b.y2)]
    return PointsAnnotation(timestamp=ts, type=PointsAnnotationType.LineLoop, points=pts, outline_color=color, thickness=thickness)


class Recorder:
    def __init__(self, path: Path | str, jpeg_quality: int = 80) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.ctx = foxglove.Context()
        self.writer = foxglove.open_mcap(path, allow_overwrite=True, context=self.ctx)
        self.quality = jpeg_quality
        self._channels: dict[str, foxglove.Channel] = {}

    def _log(self, topic: str, message, when: datetime) -> None:
        if topic not in self._channels:
            if isinstance(message, dict):
                self._channels[topic] = foxglove.Channel(topic, message_encoding="json", context=self.ctx)
            else:
                cls = getattr(foxglove.channels, f"{type(message).__name__}Channel")
                self._channels[topic] = cls(topic, context=self.ctx)
        self._channels[topic].log(message, log_time=int(when.timestamp() * 1e9))

    def look(self, fixture: Fixture, when: datetime, image: np.ndarray, products: list[Box], reads: list[Read]) -> None:
        ts = Timestamp.from_datetime(when)
        cam = fixture.camera
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            self._log(f"/{cam}/image", CompressedImage(timestamp=ts, frame_id=cam, data=jpg.tobytes(), format="jpeg"), when)
        self._log(f"/{cam}/products", ImageAnnotations(points=[_loop(p, ts, PRODUCT_COLOR, 1) for p in products]), when)
        by_id = {r.facing: r for r in reads}
        loops, texts = [], []
        for f in fixture.facings:
            r = by_id.get(f.id)
            loops.append(_loop(f.region, ts, _bgr(color_for(r)), 3))
            label = "held" if r is None else f"{r.status} {int(r.fill * 100)}%" + (" misplaced" if r.flags else "")
            texts.append(
                TextAnnotation(timestamp=ts, position=Point2(x=f.tag.x1, y=f.tag.y1), text=label, font_size=14, text_color=WHITE, background_color=SHADE)
            )
        self._log(f"/{cam}/facings", ImageAnnotations(points=loops, texts=texts), when)

    def record(self, when: datetime, record: dict) -> None:
        self._log("/oiss/shelf_observations", record, when)

    def close(self) -> None:
        self.writer.close()


def write_layout(cameras: list[str], path: Path | str) -> Path:
    """Save a Foxglove layout for this recording, in the file format the app's Layouts menu
    imports: each shelf camera on the left with its products and facings drawn over the
    photo, and the ShelfObservation records on the right."""
    from lab.recording import _split

    config: dict[str, dict] = {}

    def panel(kind: str, key: str, cfg: dict) -> str:
        pid = f"{kind}!{key}"
        config[pid] = cfg
        return pid

    images = [
        panel("Image", f"cam{i}", {
            "foxglovePanelTitle": c,
            "imageMode": {
                "imageTopic": f"/{c}/image",
                "annotations": {f"/{c}/products": {"visible": True}, f"/{c}/facings": {"visible": True}},
            },
        })
        for i, c in enumerate(dict.fromkeys(cameras))
    ]
    cols = 3 if len(images) > 4 else 2
    rows = [_split("row", images[i : i + cols]) for i in range(0, len(images), cols)]
    raw = {"diffEnabled": False, "diffMethod": "custom", "diffTopicPath": "", "showFullMessageForDiff": False, "expansion": "all"}
    records = panel("RawMessages", "observations", {
        **raw, "topicPath": "/oiss/shelf_observations", "foxglovePanelTitle": "ShelfObservation records",
    })
    grid = _split("column", rows) if rows else records
    layout = {
        "configById": config,
        "globalVariables": {},
        "userNodes": {},
        "playbackConfig": {"speed": 1},
        "layout": {"direction": "row", "first": grid, "second": records, "splitPercentage": 65} if rows else records,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(layout, indent=2) + "\n")
    return path
