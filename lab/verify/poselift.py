"""A pose rule for concealment, scored against PoseLift's per-frame shoplifting labels.

PoseLift (UNC Charlotte, WACV 2025) is real CCTV from one US store, released as tracks and
2D poses only: no pixels. Each video has a .pkl of poses and, for shoplifting videos, a .npy
with a 0 or 1 label per frame.

    .pkl: {frame: {person_id: [box, keypoints(17, 3)]}}   keypoints are COCO-17 (x, y, conf)

The README calls the box XYWH, while at least one public loader treats it as corner points,
so box_format() picks per video whichever reading holds the keypoints.

The rule is the cheap first stage of a verification pipeline: it should catch most real
concealments and leave the false alarms for the VLM and a person to weed out. For each
tracked person and each wrist it looks for a reach (the wrist extended away from the body,
as when taking an item from a shelf) followed within a few seconds by a conceal (the wrist
held at the waist or torso, where a pocket, waistband or bag is). The video is 15 fps.

PoseLift has no pixels, so it yields no OISS records: it is where the trigger is tuned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from . import safe_pickle

FPS = 15
# COCO-17
NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP = 0, 5, 6, 7, 8, 9, 10, 11, 12
WRISTS = ((L_WRI, L_SHO), (R_WRI, R_SHO))


@dataclass(frozen=True)
class Rule:
    """Thresholds are in torso lengths (shoulder midpoint to hip midpoint), so they hold at any distance."""

    reach: float = 0.85  # wrist at least this far from its shoulder
    conceal: float = 0.45  # wrist at most this far from the waist line's center
    max_gap_s: float = 3.0  # conceal must start within this long after the reach
    hold_frames: int = 4  # and last at least this many frames
    min_conf: float = 0.3  # keypoints below this confidence are treated as missing
    pad_s: float = 1.5  # frames flagged around each alert, for frame-level scoring
    cooldown_s: float = 5.0  # one alert per person per this long


@dataclass
class Alert:
    video: str
    person: int
    wrist: str
    reach_frame: int
    conceal_frame: int
    end_frame: int

    @property
    def frames(self) -> range:
        return range(self.reach_frame, self.end_frame + 1)


@dataclass
class Video:
    name: str
    n_frames: int
    tracks: dict[int, dict[int, np.ndarray]]  # person -> frame -> keypoints (17, 3)
    boxes: dict[int, dict[int, np.ndarray]] = field(default_factory=dict)  # person -> frame -> x1 y1 x2 y2
    labels: np.ndarray | None = None  # per frame 0/1, None for a video without labels


def box_format(frames: dict) -> str:
    """'xywh' or 'xyxy': whichever reading of the boxes contains more confident keypoints."""
    inside = {"xywh": 0, "xyxy": 0}
    for people in list(frames.values())[:200]:
        for box, kp in people.values():
            b = np.asarray(box, float)
            kp = np.asarray(kp, float)
            ok = kp[:, 2] >= 0.3
            if not ok.any():
                continue
            x, y = kp[ok, 0], kp[ok, 1]
            for fmt, (x1, y1, x2, y2) in (("xywh", (b[0], b[1], b[0] + b[2], b[1] + b[3])), ("xyxy", tuple(b))):
                inside[fmt] += int(((x >= x1 - 2) & (x <= x2 + 2) & (y >= y1 - 2) & (y <= y2 + 2)).sum())
    return "xyxy" if inside["xyxy"] > inside["xywh"] else "xywh"


def load_video(pkl: Path, labels: Path | None = None) -> Video:
    raw = safe_pickle.load(pkl)
    if not isinstance(raw, dict):
        raise ValueError(f"{pkl}: expected a dict of frames, got {type(raw).__name__}")
    fmt = box_format(raw)
    tracks: dict[int, dict[int, np.ndarray]] = {}
    boxes: dict[int, dict[int, np.ndarray]] = {}
    for frame, people in raw.items():
        for pid, rec in (people or {}).items():
            box, kp = np.asarray(rec[0], float), np.asarray(rec[1], float).reshape(17, 3)
            if fmt == "xywh":
                box = np.array([box[0], box[1], box[0] + box[2], box[1] + box[3]])
            tracks.setdefault(int(pid), {})[int(frame)] = kp
            boxes.setdefault(int(pid), {})[int(frame)] = box
    n = (max(raw) + 1) if raw else 0
    lab = None
    if labels is not None and labels.exists():
        lab = np.load(labels, allow_pickle=False).astype(np.int8).ravel()
        n = max(n, len(lab))
    return Video(pkl.stem, n, tracks, boxes, lab)


def _point(kp: np.ndarray, i: int, min_conf: float) -> np.ndarray | None:
    return kp[i, :2] if kp[i, 2] >= min_conf else None


def _mid(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
    if a is None or b is None:
        return None
    return (a + b) / 2


def wrist_states(kp: np.ndarray, rule: Rule) -> list[tuple[str, bool, bool]]:
    """For one pose: (wrist, reaching, concealing) for each wrist that can be judged."""
    shoulders = _mid(_point(kp, L_SHO, rule.min_conf), _point(kp, R_SHO, rule.min_conf))
    hips = _mid(_point(kp, L_HIP, rule.min_conf), _point(kp, R_HIP, rule.min_conf))
    if shoulders is None or hips is None:
        return []
    torso = float(np.linalg.norm(shoulders - hips))
    if torso < 1e-3:
        return []
    waist = hips + 0.25 * (shoulders - hips)  # a little above the hip line: pockets, waistband, a bag at the hip
    out = []
    for (wri, sho), name in zip(WRISTS, ("left", "right")):
        w = _point(kp, wri, rule.min_conf)
        s = _point(kp, sho, rule.min_conf)
        if w is None or s is None:
            continue
        reaching = float(np.linalg.norm(w - s)) / torso >= rule.reach and w[1] <= hips[1]
        concealing = float(np.linalg.norm(w - waist)) / torso <= rule.conceal
        out.append((name, reaching, concealing))
    return out


def detect(video: Video, rule: Rule = Rule()) -> list[Alert]:
    """Reach-then-conceal alerts for every person and wrist in a video."""
    alerts: list[Alert] = []
    max_gap = int(rule.max_gap_s * FPS)
    cooldown = int(rule.cooldown_s * FPS)
    for pid, frames in sorted(video.tracks.items()):
        last_reach: dict[str, int] = {}
        run: dict[str, int] = {}
        last_alert = -(10**9)
        for f in sorted(frames):
            for wrist, reaching, concealing in wrist_states(frames[f], rule):
                if reaching:
                    last_reach[wrist] = f
                    run[wrist] = 0
                    continue
                if concealing and wrist in last_reach and f - last_reach[wrist] <= max_gap + run.get(wrist, 0):
                    run[wrist] = run.get(wrist, 0) + 1
                    if run[wrist] == rule.hold_frames and f - last_alert >= cooldown:
                        start = f - rule.hold_frames + 1
                        alerts.append(Alert(video.name, pid, wrist, last_reach[wrist], start, f))
                        last_alert = f
                        last_reach.pop(wrist)
                else:
                    run[wrist] = 0
    return alerts


def _segments(labels: np.ndarray) -> list[tuple[int, int]]:
    segs, start = [], None
    for i, v in enumerate(labels):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append((start, i - 1))
            start = None
    if start is not None:
        segs.append((start, len(labels) - 1))
    return segs


@dataclass
class Score:
    videos: int = 0
    alerts: int = 0
    true_alerts: int = 0  # alerts that overlap a labeled shoplifting segment
    segments: int = 0
    segments_hit: int = 0
    tp_frames: int = 0
    fp_frames: int = 0
    fn_frames: int = 0
    alerts_on_normal_videos: int = 0
    normal_videos: int = 0

    @staticmethod
    def _ratio(a: int, b: int) -> float | None:
        return a / b if b else None

    @property
    def event_precision(self) -> float | None:
        return self._ratio(self.true_alerts, self.alerts)

    @property
    def event_recall(self) -> float | None:
        return self._ratio(self.segments_hit, self.segments)

    @property
    def frame_precision(self) -> float | None:
        return self._ratio(self.tp_frames, self.tp_frames + self.fp_frames)

    @property
    def frame_recall(self) -> float | None:
        return self._ratio(self.tp_frames, self.tp_frames + self.fn_frames)


def score(videos: Iterable[Video], rule: Rule = Rule()) -> tuple[Score, list[Alert]]:
    s = Score()
    every: list[Alert] = []
    pad = int(rule.pad_s * FPS)
    for v in videos:
        s.videos += 1
        alerts = detect(v, rule)
        every.extend(alerts)
        labels = v.labels if v.labels is not None else np.zeros(v.n_frames, np.int8)
        if not labels.any():
            s.normal_videos += 1
            s.alerts_on_normal_videos += len(alerts)
        flagged = np.zeros(len(labels), bool)
        for a in alerts:
            flagged[max(0, a.reach_frame - pad) : min(len(labels), a.end_frame + pad + 1)] = True
        truth = labels.astype(bool)
        s.tp_frames += int((flagged & truth).sum())
        s.fp_frames += int((flagged & ~truth).sum())
        s.fn_frames += int((~flagged & truth).sum())
        segs = _segments(labels)
        s.segments += len(segs)
        for lo, hi in segs:
            if any(a.end_frame + pad >= lo and a.reach_frame - pad <= hi for a in alerts):
                s.segments_hit += 1
        for a in alerts:
            s.alerts += 1
            if any(a.end_frame + pad >= lo and a.reach_frame - pad <= hi for lo, hi in segs):
                s.true_alerts += 1
    return s, every


def find_videos(root: Path) -> list[tuple[Path, Path | None]]:
    """Every .pkl under root, with its label .npy if one has the same name."""
    labels = {p.stem: p for p in root.rglob("*.npy")}
    return [(p, labels.get(p.stem)) for p in sorted(root.rglob("*.pkl"))]


def report(s: Score, rule: Rule) -> str:
    pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    return "\n".join(
        [
            "# PoseLift: reach-then-conceal rule",
            "",
            f"Rule: reach >= {rule.reach} torso lengths, conceal <= {rule.conceal} from the waist, "
            f"within {rule.max_gap_s} s, held {rule.hold_frames} frames.",
            "",
            "| Measure | Value |",
            "|---|---|",
            f"| Videos | {s.videos} ({s.normal_videos} without shoplifting) |",
            f"| Alerts | {s.alerts} ({s.alerts_on_normal_videos} on videos without shoplifting) |",
            f"| Event precision (alerts that overlap a shoplifting segment) | {pct(s.event_precision)} |",
            f"| Event recall (shoplifting segments with an alert) | {pct(s.event_recall)} of {s.segments} |",
            f"| Frame precision | {pct(s.frame_precision)} |",
            f"| Frame recall | {pct(s.frame_recall)} |",
            "",
            "A trigger is meant to over-fire: what matters here is recall, because the VLM and a person",
            "remove false alarms later, but nothing recovers a concealment the trigger missed.",
            "",
        ]
    )
