"""Exercise 1 end to end: Perceive frames -> PeopleNet -> floor points -> ZoneMetric.

    frames (every camera in step)
      -> left sensor, 960x544 RGB tensor
      -> PeopleNet on ONNX Runtime, decoded and NMS'd into boxes
      -> person boxes cast to floor points through each camera's calibration
      -> points merged across overlapping cameras
      -> people per zone per frame
      -> ZoneMetric per zone per 1-minute window, written as an OISS store day
plus, where the scenario has ground truth, a score against its floor tracks, and an MCAP
recording for Foxglove.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from lab.oiss import Day

from .models import Detector
from .occupancy import OccupancySeries, Placement, floor_points, merge_views
from .perceive import Scenario
from .recording import Recorder
from .score import Score, markdown
from .store import STORES_DIR, FloorFrame, camera_id, layout_record


@dataclass
class ScenarioResult:
    name: str
    frames: int = 0
    latency_ms: list[float] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    score: dict | None = None


def scenario_starts(day_start: datetime, scenarios: list[Scenario], gap_minutes: int = 5) -> list[datetime]:
    """Lay scenarios out one after another on the lab day, each starting on a whole minute
    so its 1-minute windows line up with the clock. Perceive strips recording dates."""
    starts, t = [], day_start
    for s in scenarios:
        starts.append(t)
        n = s.ground_truth.frames if s.ground_truth else 0
        length = timedelta(seconds=max(n / s.fps, 60))
        t = (t + length + timedelta(minutes=gap_minutes)).replace(second=0, microsecond=0)
    return starts


def run(
    scenarios: list[Scenario],
    detector: Detector,
    out: Path,
    day_start: datetime,
    *,
    mcap: Path | None = None,
    stride: int = 1,
    limit: int | None = None,
    placement: Placement = Placement(),
    zones_dir: Path = STORES_DIR,
    log=print,
) -> list[ScenarioResult]:
    keys = {s.scene_key for s in scenarios}
    if len(keys) != 1:
        raise ValueError(f"one store day holds one scene; these scenarios span {sorted(keys)}")
    layout = layout_record(scenarios[0], day_start - timedelta(hours=1), zones_dir)
    zones = layout["data"]["zones"]
    frame = FloorFrame.from_bounds(scenarios[0].floor_bounds)
    day = Day(layout, f"{day_start:%Y-%m-%d}")
    recorder = Recorder(mcap) if mcap else None
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    spec = detector.spec

    results = []
    try:
        for scenario, start in zip(scenarios, scenario_starts(day_start, scenarios)):
            log(f"{scenario.name}: {len(scenario.cameras)} cameras from {start:%H:%M}")
            cams = {c.name: c for c in scenario.cameras}
            series = OccupancySeries(zones, start, scenario.fps)
            gt = scenario.ground_truth
            score = Score() if gt else None
            result = ScenarioResult(scenario.name)
            for frame_no, images in scenario.frames(stride=stride, limit=limit):
                when = series.time_of(frame_no)
                dets = {}
                for name, image in images.items():
                    boxes, ms = detector.infer(image)
                    result.latency_ms.append(ms)
                    dets[name] = boxes
                people = merge_views(floor_points(dets, cams, frame, placement))
                counts = series.add(frame_no, people)
                truth_world = gt.at(frame_no) if gt else None
                if score is not None:
                    score.add(zones, people, frame.to_plan(truth_world))
                if recorder:
                    for name, image in images.items():
                        truth_px = None
                        if truth_world is not None and len(truth_world):
                            pts3 = np.column_stack([truth_world, np.full(len(truth_world), placement.height)])
                            px = cams[name].project(pts3)
                            truth_px = px[cams[name].in_image(px)]
                        recorder.frame(camera_id(name), when, image, [d for d in dets[name] if d.label == "person"], truth_px)
                    recorder.json("/floor/people", when, {"people": [{"x": p.x, "y": p.y, "score": p.score, "cameras": list(p.cameras)} for p in people], "zones": counts})
                result.frames += 1
                if result.frames % 50 == 0:
                    log(f"  frame {frame_no}: {sum(counts.values())} people")
            result.records = series.records(model=spec.provenance, scenario=scenario.name.split("_")[0])
            for rec in result.records:
                day.add(rec)
                if recorder:
                    recorder.json("/oiss/zone_metrics", datetime.fromisoformat(rec["time"]), rec)
            if score is not None:
                result.score = score.summary(series)
                base = reports / f"{scenario.name}-{spec.key}"
                base.with_suffix(".json").write_text(json.dumps(result.score, indent=2) + "\n")
                base.with_suffix(".md").write_text(markdown(scenario.name, spec.name, result.score))
            results.append(result)
    finally:
        if recorder:
            recorder.close()
    folder = day.write(out)
    log(f"wrote {folder}")
    return results
