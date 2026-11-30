"""RetailAction (Standard AI): take events, and a shelf-sweep trigger on them.

Each sample is one shopper at a shelf, seen by two synchronized ceiling cameras:

    sample_xxxxx/rank0_video.mp4   first view, at most 32 frames
    sample_xxxxx/rank1_video.mp4   second view
    sample_xxxxx/metadata.json     labels, poses, frame timestamps

The labels sit at content.labels.action, one per interaction:

    {"label": "take" | "put" | "touch", "start": 0.31, "end": 0.48,
     "spatial": {"action_cam": {"rank0": {"x": 0.52, "y": 0.40}, "rank1": {...}}}}

start and end are fractions of the clip, and x, y are fractions of the frame. Faces are
already blurred and store names removed.

A shelf sweep, many items taken from one spot in a short span, is a classic organized retail
crime pattern and the trigger here: at least min_takes take events whose touch points lie
within radius of each other. The labels stand in for a take detector, so the trigger is
exact and the VLM step is measured on whether it agrees. Clips with a single take are the
controls: they stand in for a noisy detector's false alarms.

Standard AI's license: use, copies and derived work are allowed; anything shared must credit
Standard Cognition, carry a copy of the license and its NOTICE text, and keep people
deidentified. Commercial use past $10,000 in revenue needs Standard's own license.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NOTICE = "This Dataset is licensed under the Standard.AI Dataset License, Copyright © Standard Corp. All Rights Reserved."


@dataclass(frozen=True)
class Action:
    label: str
    start: float
    end: float
    x: float | None  # rank0 touch point, fraction of the frame
    y: float | None


@dataclass(frozen=True)
class Sample:
    id: str
    folder: Path
    actions: tuple[Action, ...]

    @property
    def video(self) -> Path:
        return self.folder / "rank0_video.mp4"

    @property
    def takes(self) -> list[Action]:
        return [a for a in self.actions if a.label == "take"]


@dataclass(frozen=True)
class SweepRule:
    min_takes: int = 3
    radius: float = 0.15  # in rank0 frame widths


def _content(meta: dict) -> dict:
    return meta.get("content", meta) if isinstance(meta, dict) else {}


def parse_actions(meta: dict) -> tuple[Action, ...]:
    labels = (_content(meta).get("labels") or {}).get("action") or []
    out = []
    for a in labels:
        point = (((a.get("spatial") or {}).get("action_cam") or {}).get("rank0")) or {}
        out.append(
            Action(
                str(a.get("label", "")).lower(),
                float(a.get("start", 0.0)),
                float(a.get("end", 0.0)),
                float(point["x"]) if "x" in point else None,
                float(point["y"]) if "y" in point else None,
            )
        )
    return tuple(sorted(out, key=lambda a: a.start))


def load_sample(folder: Path) -> Sample:
    meta = json.loads((folder / "metadata.json").read_text())
    return Sample(folder.name, folder, parse_actions(meta))


def find_samples(root: Path) -> list[Sample]:
    return [load_sample(p.parent) for p in sorted(root.rglob("metadata.json")) if (p.parent / "rank0_video.mp4").exists()]


def is_sweep(sample: Sample, rule: SweepRule = SweepRule()) -> bool:
    """True when at least min_takes takes touch within radius of one another."""
    pts = np.array([(a.x, a.y) for a in sample.takes if a.x is not None and a.y is not None], float)
    if len(pts) < rule.min_takes:
        return False
    for p in pts:
        if int((np.linalg.norm(pts - p, axis=1) <= rule.radius).sum()) >= rule.min_takes:
            return True
    return False


def candidates(samples: list[Sample], rule: SweepRule = SweepRule(), controls: int = 10, seed: int = 5) -> tuple[list[Sample], list[Sample]]:
    """(sweeps the trigger flags, a seeded sample of single-take clips as false-alarm controls)."""
    sweeps = [s for s in samples if is_sweep(s, rule)]
    singles = [s for s in samples if len(s.takes) == 1]
    rng = np.random.default_rng(seed)
    picked = sorted(rng.choice(len(singles), size=min(controls, len(singles)), replace=False)) if singles else []
    return sweeps, [singles[i] for i in picked]
