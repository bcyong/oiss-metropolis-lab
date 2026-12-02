"""Exercise 1 end to end: Perceive frames -> person detector -> floor points -> ZoneMetric.

    frames (every camera in step)
      -> left sensor, 960x544 RGB tensor
      -> PeopleNet Transformer v2 or PeopleNet on ONNX Runtime, decoded into person boxes
      -> boxes in a camera's ignore zones dropped (a lamp, a privacy blur), if given
      -> person boxes cast to floor points through each camera's calibration
      -> points moved by a camera's learned correction, if given
      -> points merged across overlapping cameras
      -> people per zone per frame
      -> ZoneMetric per zone per window (1 minute unless --window says), written as an OISS store day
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

from lab.detectors.ignore import IgnoreZones
from lab.detectors.models import Detector
from lab.perceive.dataset import Scenario, scenario_starts
from lab.perceive.geometry import point_in_polygon
from lab.perceive.occupancy import OccupancySeries, Placement, floor_points, merge_views
from lab.recording import Recorder
from lab.perceive.store import FloorFrame, camera_id, layout_record

from .score import Score, markdown

ZONES_DIR = Path(__file__).resolve().parents[1] / "zones"  # this exercise's zone files


@dataclass
class ScenarioResult:
    name: str
    frames: int = 0
    latency_ms: list[float] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    score: dict | None = None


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
    zones_dir: Path | None = ZONES_DIR,
    ignore: IgnoreZones | None = None,
    offsets=None,
    window: int = 60,
    log=print,
) -> list[ScenarioResult]:
    keys = {s.scene_key for s in scenarios}
    if len(keys) != 1:
        raise ValueError(f"one store day holds one scene; these scenarios span {sorted(keys)}")
    layout = layout_record(scenarios[0], day_start - timedelta(hours=1), zones_dir)
    zones = layout["data"]["zones"]
    frame = FloorFrame.from_bounds(scenarios[0].floor_bounds)
    day = Day(layout, f"{day_start:%Y-%m-%d}")
    recorder = None
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    spec = detector.spec

    results = []
    try:
        for scenario, start in zip(scenarios, scenario_starts(day_start, scenarios)):
            log(f"{scenario.name}: {len(scenario.cameras)} cameras from {start:%H:%M}")
            cams = {c.name: c for c in scenario.cameras}
            series = OccupancySeries(zones, start, scenario.fps, window=window)
            if mcap:
                recorder = Recorder(recording_path(mcap, scenario.name))
            gt = scenario.ground_truth
            score = Score() if gt else None
            result = ScenarioResult(scenario.name)
            for frame_no, images in scenario.frames(stride=stride, limit=limit):
                when = series.time_of(frame_no)
                dets, dropped = {}, {}
                for name, image in images.items():
                    boxes, ms = detector.infer(image)
                    result.latency_ms.append(ms)
                    if ignore is not None:
                        boxes, dropped[name] = ignore.split(name, boxes)
                    dets[name] = boxes
                points = floor_points(dets, cams, frame, placement, offsets=offsets)
                people = merge_views(points)
                counts = series.add(frame_no, people)
                truth_world = gt.at(frame_no) if gt else None
                truth_plan = frame.to_plan(truth_world) if truth_world is not None else None
                if score is not None:
                    score.add(zones, people, truth_plan, points=points)
                if recorder:
                    for name, image in images.items():
                        truth_px = None
                        if truth_world is not None and len(truth_world):
                            pts3 = np.column_stack([truth_world, np.full(len(truth_world), placement.height)])
                            px = cams[name].project(pts3)
                            truth_px = px[cams[name].in_image(px)]
                        zone_boxes = [(z.x1, z.y1, z.x2, z.y2) for z in ignore.for_camera(name)] if ignore else None
                        recorder.frame(
                            camera_id(name),
                            when,
                            image,
                            [d for d in dets[name] if d.label == "person"],
                            truth_px,
                            ignore_zones=zone_boxes,
                            dropped=len(dropped.get(name, [])),
                        )
                    recorder.json("/floor/people", when, floor_message(zones, people, points, dets, truth_plan, dropped))
                result.frames += 1
                if result.frames % 50 == 0:
                    log(f"  frame {frame_no}: {sum(counts.values())} people")
            result.records = series.records(model=spec.provenance, scenario=scenario.name.split("_")[0])
            for rec in result.records:
                day.add(rec)
                if recorder:
                    recorder.json("/oiss/zone_metrics", datetime.fromisoformat(rec["time"]), rec)
            if recorder:
                _close(recorder, zones, log)
                recorder = None
            if score is not None:
                result.score = score.summary(series)
                base = reports / scenario.name
                base.with_suffix(".json").write_text(json.dumps(result.score, indent=2) + "\n")
                base.with_suffix(".md").write_text(markdown(scenario.name, spec.name, result.score))
            results.append(result)
    finally:
        if recorder:
            _close(recorder, zones, log)
    folder = day.write(out / "oiss")
    log(f"OISS records: {folder}")
    return results


def recording_path(mcap: Path, scenario: str) -> Path:
    """One recording per testcase, so each file covers only its own clip, with no gap where the
    lab day moves to the next one. mcap is a folder: <folder>/<testcase>.mcap. A file name ending
    in .mcap still works as before: out/people.mcap becomes out/people-<testcase>.mcap."""
    mcap = Path(mcap)
    if mcap.suffix == ".mcap":
        return mcap.with_name(f"{mcap.stem}-{scenario}.mcap")
    return mcap / f"{scenario}.mcap"


def _close(recorder: Recorder, zones: list[dict], log) -> None:
    recorder.close()
    layout = recorder.write_layout([(z["id"], z.get("name", z["id"])) for z in zones])
    log(f"recording: {recorder.path}, Foxglove layout: {layout}")


def floor_message(zones: list[dict], people, points, dets: dict, truth_plan, dropped: dict | None = None) -> dict:
    """One frame on the floor: the people found, per camera what the model found, what its
    ignore zones dropped and what reached the floor, and with ground truth, where the tracks put everyone. counts and
    cameras are lists, in zone and camera order, so Foxglove plots can index them."""
    msg = {
        "people": [{"x": p.x, "y": p.y, "score": p.score, "cameras": list(p.cameras)} for p in people],
        "zones": {},
        "counts": [],
        "cameras": [
            {
                "camera": camera_id(name),
                "boxes": sum(d.label == "person" for d in boxes),
                "ignored": len((dropped or {}).get(name, [])),
                "onFloor": sum(cam == name for cam, *_ in points),
            }
            for name, boxes in dets.items()
        ],
    }
    for z in zones:
        poly = [(q["x"], q["y"]) for q in z["polygon"]]
        n = sum(point_in_polygon(p.x, p.y, poly) for p in people)
        entry = {"zone": z["id"], "people": n}
        if truth_plan is not None:
            entry["truth"] = int(sum(point_in_polygon(x, y, poly) for x, y in truth_plan))
        msg["zones"][z["id"]] = n
        msg["counts"].append(entry)
    if truth_plan is not None:
        msg["truth"] = [{"x": round(float(x), 3), "y": round(float(y), 3)} for x, y in truth_plan]
    return msg
