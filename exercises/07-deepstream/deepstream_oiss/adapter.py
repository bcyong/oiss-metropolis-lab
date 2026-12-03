"""DeepStream's messages -> OISS: the adapter a retailer would put between a DeepStream
deployment and an OISS store day.

For each testcase on the lab day:

  detect pass   boxes per camera per frame -> floor points -> merged across cameras
                -> ZoneMetric per zone per window (the same code as exercise 1)
  track pass    tracked boxes -> floor points -> per-camera tracks joined into shoppers
                -> ShopperPath per shopper (paths.py)

Every record names DeepStream as the producing system and this adapter in
provenance.adapter, and is checked against the OISS schemas as the store day is written.
A message or box the adapter can't read is left out and counted in the report with the
reason, as OISS adapters do.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from lab.oiss import Day
from lab.perceive.dataset import SENSOR_SIZE, Scenario, scenario_starts
from lab.perceive.occupancy import OccupancySeries, Placement, floor_points, merge_views
from lab.perceive.store import FloorFrame, camera_id, layout_record
from lab.recording import Recorder

from . import paths
from .match import Match, load_reference
from .payloads import CameraPayloads, read

ADAPTER = {"name": "oiss-metropolis-lab deepstream adapter", "version": "0.1"}


@dataclass
class TestcaseResult:
    name: str
    frames: int = 0
    zone_metrics: int = 0
    shopper_paths: int = 0
    shoppers_joined: int = 0
    camera_tracks: int = 0
    passes: dict[str, dict] = field(default_factory=dict)  # pass -> messages, frames, rejected, scaled
    match: dict | None = None


def system_name(gpu: dict) -> str:
    version = gpu.get("deepstream")
    return f"NVIDIA DeepStream {version}" if version else "NVIDIA DeepStream"


def load_pass(folder: Path, name: str, scenario: Scenario) -> dict[str, CameraPayloads] | None:
    base = folder / "payloads" / name / scenario.name
    if not base.exists():
        return None
    found = {c.name: read(base / c.name, SENSOR_SIZE[0]) for c in scenario.cameras}
    return found if any(p.messages for p in found.values()) else None


def adapt(
    scenarios: list[Scenario],
    folder: Path,
    out: Path,
    day_start: datetime,
    *,
    model: dict[str, str],
    zones_dir: Path | None = None,
    window: int = 60,
    reference_dir: Path | None = None,
    mcap: Path | None = None,
    placement: Placement = Placement(),
    salt: str | None = None,
    log=print,
) -> list[TestcaseResult]:
    """Write the OISS store day to out/oiss and the per-testcase reports to out/reports."""
    keys = {s.scene_key for s in scenarios}
    if len(keys) != 1:
        raise ValueError(f"one store day holds one scene; these testcases span {sorted(keys)}")
    gpu = _json(folder / "gpu.json") or {}
    provenance = {"system": system_name(gpu), "adapter": dict(ADAPTER)}
    layout = layout_record(scenarios[0], day_start - timedelta(hours=1), zones_dir)
    zones = layout["data"]["zones"]
    floor = FloorFrame.from_bounds(scenarios[0].floor_bounds)
    day = Day(layout, f"{day_start:%Y-%m-%d}")
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    results, all_paths = [], []
    for scenario, start in zip(scenarios, scenario_starts(day_start, scenarios)):
        result = TestcaseResult(scenario.name)
        cams = {c.name: c for c in scenario.cameras}
        detect = load_pass(folder, "detect", scenario)
        track = load_pass(folder, "track", scenario)
        if detect is None and track is None:
            raise FileNotFoundError(
                f"no DeepStream messages for {scenario.name} under {folder / 'payloads'}. "
                "Run gpu.py in the DeepStream container first (see the README)."
            )
        for name, found in (("detect", detect), ("track", track)):
            if found is not None:
                result.passes[name] = pass_summary(found)
        boxes = detect or track
        frame_count = max((max(p.frames, default=-1) for p in boxes.values()), default=-1) + 1
        result.frames = frame_count
        scored = any(p.has_scores for p in boxes.values())

        series = OccupancySeries(zones, start, scenario.fps, window=window)
        reference = _reference(reference_dir, scenario.name)
        match = Match() if reference else None
        recorder = Recorder(mcap / f"{scenario.name}.mcap") if mcap else None
        try:
            frames_iter = scenario.frames() if recorder else ((f, None) for f in range(frame_count))
            for frame_no, images in frames_iter:
                if frame_no >= frame_count:
                    break
                dets = {name: p.detections(frame_no) for name, p in boxes.items()}
                people = merge_views(floor_points(dets, cams, floor, placement))
                series.add(frame_no, people)
                if match is not None and frame_no in reference[1].get(next(iter(cams)), {}):
                    ref = {name: reference[1].get(name, {}).get(frame_no, []) for name in cams}
                    for name in cams:
                        match.add(dets[name], ref[name])
                    ref_people = merge_views(floor_points(ref, cams, floor, placement))
                    match.count_errors.append(len(people) - len(ref_people))
                    match.frames += 1
                if recorder:
                    when = series.time_of(frame_no)
                    for name, image in images.items():
                        recorder.frame(camera_id(name), when, image, dets[name])
                    recorder.json("/floor/people", when, {
                        "people": [{"x": p.x, "y": p.y, "cameras": list(p.cameras)} for p in people],
                        "counts": [{"zone": z["id"], "people": n} for z, n in zip(zones, _zone_counts(people, zones))],
                    })
            records = series.records(model=model, scenario=scenario.name.split("_")[0])
            for rec in records:
                rec["data"]["provenance"].update(provenance)
                if not scored:
                    rec["data"].pop("confidence", None)  # DeepStream's minimal messages carry no score
                day.add(rec)
                if recorder:
                    recorder.json("/oiss/zone_metrics", datetime.fromisoformat(rec["time"]), rec)
            result.zone_metrics = len(records)

            if track is not None and any(p.has_tracks for p in track.values()):
                points = paths.track_points(track, cams, floor, placement)
                shoppers = paths.join(points)
                result.camera_tracks = len({(p.camera, p.track) for pts in points.values() for p in pts})
                result.shoppers_joined = len(shoppers)
                recs = paths.path_records(shoppers, start, scenario.fps, zones, model=model, provenance=provenance, salt=salt)
                result.shopper_paths = len(recs)
                all_paths.extend(recs)
                if recorder:
                    for rec in recs:
                        recorder.json("/oiss/shopper_paths", datetime.fromisoformat(rec["time"]), rec)
        finally:
            if recorder:
                recorder.close()
                recorder.write_layout([(z["id"], z.get("name", z["id"])) for z in zones])
        if match is not None:
            result.match = match.summary()
            result.match.update({k: reference[0].get(k) for k in ("provider", "msPerImage", "stride")})
        (reports / f"{scenario.name}.json").write_text(json.dumps(result.__dict__, indent=2, default=str) + "\n")
        log(f"{scenario.name}: {result.zone_metrics} ZoneMetric, {result.shopper_paths} ShopperPath"
            + (f", boxes agree {result.match['f1']:.1%}" if result.match else ""))
        results.append(result)
    for rec in paths.number(all_paths, day_start):
        day.add(rec)
    folder_out = day.write(out / "oiss")
    log(f"OISS records: {folder_out}")
    return results


def pass_summary(found: dict[str, CameraPayloads]) -> dict:
    return {
        "messages": sum(p.messages for p in found.values()),
        "framesWithBoxes": sum(sum(1 for b in p.frames.values() if b) for p in found.values()),
        "boxes": sum(len(b) for p in found.values() for b in p.frames.values()),
        "rejected": [r for p in found.values() for r in p.rejected][:20],
        "rejectedCount": sum(len(p.rejected) for p in found.values()),
        "scaledFromStereoFrame": any(p.scaled for p in found.values()),
        "scores": any(p.has_scores for p in found.values()),
        "sensorIds": sorted({s for p in found.values() for s in p.sensor_ids}),
    }


def _zone_counts(people, zones) -> list[int]:
    from lab.perceive.occupancy import zone_counts

    found = zone_counts(people, zones)
    return [len(found[z["id"]]) for z in zones]


def _reference(folder: Path | None, name: str):
    path = folder / f"{name}.json" if folder else None
    return load_reference(path) if path and path.exists() else None


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def throughput(folder: Path) -> dict | None:
    return _json(folder / "bench.json")


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None
