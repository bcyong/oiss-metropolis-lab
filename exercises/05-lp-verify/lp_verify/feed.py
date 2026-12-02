"""A local alert feed (feed.html) and an MCAP recording of the verified clips.

feed.html lists every candidate: its blurred clip or a blurred frame, the trigger, the
VLM's verdict and reason, the point it marked, and the Incident id when one was written.
It goes in a run's reports/ folder beside report.md, and plays the evidence clips from the run's
oiss/ folder. Open it in a browser. It stays on your disk: it shows dataset footage.

The MCAP holds, per candidate, the blurred sampled frames on /lp/frames with the VLM's point
on /lp/point, and the alert line as JSON on /lp/alerts, so Foxglove shows the same alert
next to the frames it judged. write_layout() saves a Foxglove layout beside it, in the app's
own layout file format, as exercises 1 to 3 do: the frames with the point on the left, the
alerts on the right. Import it from the Layouts menu.
"""

from __future__ import annotations

import html
import json
from datetime import timedelta
from pathlib import Path

import cv2

from .pipeline import Outcome
from .store import DATE, STORE


def write_feed(outcomes: list[Outcome], out: Path) -> Path:
    """Write feed.html and its thumbnails under out, a run's reports/ folder."""
    thumbs = out / "feed"
    thumbs.mkdir(parents=True, exist_ok=True)
    cards = []
    for o in outcomes:
        c, v = o.candidate, o.verdict
        if o.evidence_id:
            media = f'<video controls muted loop src="../oiss/{STORE}/evidence/{DATE}/{o.evidence_id}.mp4"></video>'
        else:
            idx = (v.point or {}).get("frame", 0) if v else 0
            frame = o.frames[min(idx, len(o.frames) - 1)][1] if o.frames else None
            name = f"{c.source}-{c.clip_id}.jpg"
            if frame is not None:
                cv2.imwrite(str(thumbs / name), frame)
            media = f'<img alt="" src="feed/{html.escape(name)}">'
        verdict = "no answer" if v is None else ("backed" if v.verdict else "not backed")
        point = "" if not (v and v.point) else f" Item marked at ({v.point['x']:.2f}, {v.point['y']:.2f}) in frame {v.point['frame'] + 1}."
        cards.append(
            f'<article class="{"yes" if o.backed else "no"}">{media}<div>'
            f"<h2>{html.escape(c.source)} {html.escape(c.clip_id)} <span>{html.escape(verdict)}</span></h2>"
            f"<p><b>Trigger:</b> {html.escape(c.trigger)}, {html.escape(c.rule)}</p>"
            f"<p><b>VLM:</b> {html.escape(v.reason if v else '')}{html.escape(point)}"
            f"{'' if not v else f' Confidence {v.confidence:.2f}, {html.escape(v.model)}.'}</p>"
            f"<p><b>Dataset says:</b> {html.escape(c.truth_note)}</p>"
            f"<p><b>OISS:</b> {html.escape(o.incident_id or 'nothing written, kept in review-log.jsonl')}</p>"
            "</div></article>"
        )
    page = (
        "<!doctype html><meta charset=utf-8><title>Loss prevention alerts</title>"
        "<style>body{font:15px system-ui;margin:24px;max-width:980px;color:#222;background:#fafafa}"
        "article{display:flex;gap:16px;background:#fff;border-left:4px solid #bbb;margin:12px 0;padding:12px}"
        "article.yes{border-color:#d33}video,img{width:320px;border-radius:4px;background:#000}"
        "h2{font-size:16px;margin:0 0 6px}h2 span{font-weight:400;color:#666}p{margin:4px 0}</style>"
        f"<h1>Loss prevention alerts, {STORE}, {DATE}</h1>"
        "<p>Faces are blurred before any frame is stored or sent to the model. An Incident is a signal for a person to review, not an accusation.</p>"
        + "".join(cards)
    )
    path = out / "feed.html"
    path.write_text(page)
    return path


def write_mcap(outcomes: list[Outcome], path: Path) -> Path:
    import foxglove
    from foxglove.messages import CircleAnnotation, Color, CompressedImage, ImageAnnotations, Point2, Timestamp

    path.parent.mkdir(parents=True, exist_ok=True)
    ctx = foxglove.Context()
    writer = foxglove.open_mcap(path, allow_overwrite=True, context=ctx)
    images = foxglove.channels.CompressedImageChannel("/lp/frames", context=ctx)
    points = foxglove.channels.ImageAnnotationsChannel("/lp/point", context=ctx)
    alerts = foxglove.Channel("/lp/alerts", message_encoding="json", context=ctx)
    red = Color(r=0.95, g=0.2, b=0.2, a=1.0)
    for o in outcomes:
        step = max(o.seconds, 1.0) / max(1, len(o.frames))
        for k, (_, frame) in enumerate(o.frames):
            when = o.when + timedelta(seconds=k * step)
            ns = int(when.timestamp() * 1e9)
            ts = Timestamp.from_datetime(when)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                images.log(CompressedImage(timestamp=ts, frame_id="lp", data=jpg.tobytes(), format="jpeg"), log_time=ns)
            v = o.verdict
            circles = []
            if v and v.point and v.point["frame"] == k:
                h, w = frame.shape[:2]
                circles.append(CircleAnnotation(timestamp=ts, position=Point2(x=v.point["x"] * w, y=v.point["y"] * h), diameter=28, thickness=3, outline_color=red))
            points.log(ImageAnnotations(circles=circles), log_time=ns)
        c, v = o.candidate, o.verdict
        alerts.log(
            json.dumps({"clip": f"{c.source}/{c.clip_id}", "trigger": c.trigger, "rule": c.rule,
                        "verdict": None if v is None else v.verdict, "reason": v.reason if v else None,
                        "incident": o.incident_id}).encode(),
            log_time=int(o.when.timestamp() * 1e9),
        )
    writer.close()
    return path


def layout() -> dict:
    """A Foxglove layout, in the file format the app's Layouts menu imports and exports."""
    raw = {"diffEnabled": False, "diffMethod": "custom", "diffTopicPath": "", "showFullMessageForDiff": False, "expansion": "all"}
    return {
        "configById": {
            "Image!frames": {
                "foxglovePanelTitle": "Blurred frames sent to the VLM, with the item it marked",
                "imageMode": {"imageTopic": "/lp/frames", "annotations": {"/lp/point": {"visible": True}}},
            },
            "RawMessages!alerts": {**raw, "topicPath": "/lp/alerts", "foxglovePanelTitle": "Alert: trigger, verdict and Incident"},
        },
        "globalVariables": {},
        "userNodes": {},
        "playbackConfig": {"speed": 1},
        "layout": {"direction": "row", "first": "Image!frames", "second": "RawMessages!alerts", "splitPercentage": 65},
    }


def write_layout(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(layout(), indent=2) + "\n")
    return path
