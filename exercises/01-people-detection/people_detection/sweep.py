"""Score detection settings against ground truth, to pick them for a camera setup.

Each view setup (stretch or letterbox, upright only or all four turns) runs the network
once at the lowest threshold; the other thresholds replay those boxes, so a sweep of
three thresholds over four setups costs four passes, not twelve.
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

from lab.detectors import Detector, Replay, with_views
from lab.detectors.models import SPECS
from lab.perceive.dataset import Scenario
from lab.perceive.occupancy import Placement

from .pipeline import run

SETUPS = [
    ("stretch", False, (0,)),
    ("letterbox", True, (0,)),
    ("stretch, 4 turns", False, (0, 90, 180, 270)),
    ("letterbox, 4 turns", True, (0, 90, 180, 270)),
]
THRESHOLDS = (0.4, 0.2, 0.1)


def sweep(
    scenario: Scenario,
    model: str,
    provider: str,
    day_start: datetime,
    *,
    limit: int | None = 30,
    thresholds: tuple[float, ...] = THRESHOLDS,
    setups=SETUPS,
    placement: Placement = Placement(),
    detector_factory=None,
    ignore=None,
    log=print,
) -> list[dict]:
    thresholds = tuple(sorted(thresholds))
    make = detector_factory or (lambda t: Detector(SPECS[model], provider, threshold=t))
    base = make(thresholds[0])
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, lb, turns in setups:
            replay = Replay(with_views(base, letterbox=lb, rotations=turns))
            for i, t in enumerate(thresholds):
                det = replay if i == 0 else replay.at(t)
                (res,) = run(
                    [scenario],
                    det,
                    Path(tmp) / f"{len(rows)}",
                    day_start,
                    limit=limit,
                    placement=placement,
                    ignore=ignore,
                    log=lambda *_: None,
                )
                s = res.score or {}
                zones = s.get("zones", {})
                row = {
                    "setup": name,
                    "threshold": t,
                    "precision": s.get("precision"),
                    "recall": s.get("recall"),
                    "f1": s.get("f1"),
                    "positionErrorM": s.get("meanPositionErrorM"),
                    "countMAE": {z: v["countMAE"] for z, v in zones.items()},
                    "countBias": {z: v["countBias"] for z, v in zones.items()},
                    "msPerImage": round(sum(res.latency_ms) / max(len(res.latency_ms), 1), 1),
                }
                rows.append(row)
                log(f"  {name}, threshold {t}: F1 {row['f1']}, recall {row['recall']}, precision {row['precision']}")
    return rows


def markdown(scenario: str, model: str, frames: int | None, rows: list[dict]) -> str:
    best = max(rows, key=lambda r: r["f1"] or 0) if rows else None
    lines = [
        f"# {scenario}: {model} detection settings against ground truth",
        "",
        f"{frames or 'All'} frames per setting. A detection matches a track point within 0.75 m.",
        "",
        "| Setup | Threshold | Precision | Recall | F1 | Position error | Count MAE | Count bias | ms per image |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mae = ", ".join(f"{v}" for v in r["countMAE"].values())
        bias = ", ".join(f"{v:+}" for v in r["countBias"].values())
        mark = " **(best)**" if r is best else ""
        lines.append(
            f"| {r['setup']}{mark} | {r['threshold']} | {r['precision']} | {r['recall']} | {r['f1']} | "
            f"{r['positionErrorM'] if r['positionErrorM'] is not None else 'n/a'} m | {mae} | {bias} | {r['msPerImage']} |"
        )
    if best:
        flags = []
        if "letterbox" in best["setup"]:
            flags.append("--letterbox")
        if "turns" in best["setup"]:
            flags.append("--rotations 0,90,180,270")
        flags.append(f"--threshold {best['threshold']}")
        lines += ["", f"Best F1 here: `{' '.join(flags)}`."]
    return "\n".join(lines) + "\n"
