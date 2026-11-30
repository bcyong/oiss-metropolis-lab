"""Exercise 2 end to end: detections -> tracks -> zones -> store KPIs as OISS ZoneMetric.

    frames (every camera in step)
      -> PeopleNet person boxes per camera (lab.detectors), or a saved copy of them
      -> boxes cast to floor points and merged across overlapping cameras (lab.perceive.occupancy)
      -> ByteTrack on the floor plan: one anonymous id per shopper while in view
      -> per zone and window: traffic, occupancy, dwell, and for a checkout line its
         length and wait
      -> ZoneMetric per zone per window, in an OISS store day, and optionally on MQTT
plus, where the scenario has ground truth, the same KPIs computed from the true tracks
and the tracker's MOTA and IDF1 against them, an occupancy heatmap image, and an MCAP
recording for Foxglove.

With source "truth" (--truth) the dataset's own tracks replace detection and tracking. That run
needs no model, and shows what the analytics give when tracking is perfect.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from lab.detectors.boxes import Detection
from lab.perceive.occupancy import Placement, floor_points, merge_views
from lab.perceive.dataset import Scenario
from lab.perceive.dataset import scenario_starts
from lab.perceive.store import FloorFrame, camera_id, layout_record
from lab.oiss import Day

from . import mot
from .floorplan import heatmap_image, occupancy_grid
from .metrics import Path as TrackPath
from .metrics import ZoneAnalytics
from .recording import AnalyticsRecorder, projected_outlines
from .report import compare, markdown
from .tracker import TrackerParams, box_tracker, boxes_to_measurements, floor_tracker
from .zones import ZONES_DIR, StoreZones, load

TRUTH = "truth"
TRUTH_MODEL = {"name": "Perceive ground-truth tracks"}
CELL = 0.25


@dataclass
class ScenarioResult:
    name: str
    frames: int = 0
    tracks: int = 0
    latency_ms: list[float] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    tracking: dict | None = None
    kpis: dict | None = None


def truth_paths(scenario: Scenario, frame: FloorFrame) -> list[TrackPath]:
    gt = scenario.ground_truth
    if gt is None:
        return []
    return [TrackPath(t.id, t.frames, frame.to_plan(t.xy)) for t in gt.tracks if len(t.frames)]


class DetectionCache:
    """PeopleNet's boxes for one scenario, saved so tracker and zone changes rerun in seconds."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.frames: dict[int, dict[str, list[Detection]]] = {}
        if path and path.exists():
            with gzip.open(path, "rt") as f:
                raw = json.load(f)
            self.frames = {int(k): {cam: [Detection(*d) for d in ds] for cam, ds in v.items()} for k, v in raw.items()}

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        raw = {str(k): {cam: [[d.label, d.score, d.x1, d.y1, d.x2, d.y2] for d in ds] for cam, ds in v.items()} for k, v in self.frames.items()}
        with gzip.open(self.path, "wt") as f:
            json.dump(raw, f)


def _frames_needed(scenario: Scenario, stride: int, limit: int | None) -> list[int] | None:
    gt = scenario.ground_truth
    if gt is None:
        return None
    frames = list(range(0, gt.frames, stride))
    return frames[:limit] if limit else frames


def run(
    scenarios: list[Scenario],
    source,  # a lab.detectors Detector, or "truth"
    out: Path,
    day_start: datetime,
    *,
    mcap: Path | None = None,
    stride: int = 1,
    limit: int | None = None,
    placement: Placement = Placement(),
    offsets=None,  # a lab.perceive.offsets.FloorOffsets
    zones_dir: Path = ZONES_DIR,
    cache_dir: Path | None = None,
    params: TrackerParams | None = None,
    publisher=None,
    minutes: int = 1,
    log=print,
) -> list[ScenarioResult]:
    keys = {s.scene_key for s in scenarios}
    if len(keys) != 1:
        raise ValueError(f"one store day holds one scene; these scenarios span {sorted(keys)}")
    first = scenarios[0]
    frame = FloorFrame.from_bounds(first.floor_bounds)
    zones = load(first.scene_key, frame, zones_dir)
    layout = layout_record(first, day_start - timedelta(hours=1), zones_dir)
    day = Day(layout, f"{day_start:%Y-%m-%d}")
    truth_run = source == TRUTH
    if truth_run and any(s.ground_truth is None for s in scenarios):
        raise ValueError("--truth needs testcases with ground-truth.json")
    model = TRUTH_MODEL if truth_run else source.spec.provenance
    key = TRUTH if truth_run else source.spec.key
    device = "ground-truth-analytics" if truth_run else "store-analytics"
    recorder = AnalyticsRecorder(mcap) if mcap else None
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    results = []
    try:
        for scenario, start in zip(scenarios, scenario_starts(day_start, scenarios)):
            log(f"{scenario.name}: {len(scenario.cameras)} cameras from {start:%H:%M}")
            result = ScenarioResult(scenario.name)
            cache = None
            if not truth_run and cache_dir:
                cut = getattr(source, "threshold", None)
                tag = f"-t{cut:g}" if cut is not None else ""  # boxes saved at one cut-off don't serve another
                cache = DetectionCache(cache_dir / f"{scenario.name}-{key}{tag}-s{stride}-n{limit or 'all'}.json.gz")
            frames, paths = _track(scenario, start, source, frame, placement, offsets, stride, limit, cache, recorder, zones, params, result, log)
            truth = truth_paths(scenario, frame)
            if truth_run:
                frames = np.array(_frames_needed(scenario, stride, limit) or [], int)
                paths = truth
            result.frames = len(frames)
            result.tracks = len(paths)
            lab = ZoneAnalytics(zones, frames, start, scenario.fps, paths)
            result.records = lab.records(model=model, scenario=scenario.name.split("_")[0], device=device, minutes=minutes)
            for rec in result.records:
                day.add(rec)
                if publisher:
                    publisher.publish(rec)

            base = reports / f"{scenario.name}-{key}"
            oracle = None
            if truth and not truth_run:
                oracle = ZoneAnalytics(zones, frames, start, scenario.fps, truth)
                result.tracking = mot.score(oracle.xy, oracle.present, lab.xy, lab.present)
            if oracle is not None or truth_run:
                result.kpis = compare(lab.table(minutes), oracle.table(minutes) if oracle else None)
            summary = {"scenario": scenario.name, "source": model["name"], "frames": result.frames, "tracks": result.tracks, "tracking": result.tracking, "kpis": result.kpis}
            base.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
            base.with_suffix(".md").write_text(markdown(summary))

            grid = occupancy_grid(lab.xy, lab.present, frame.width, frame.depth, lab.frame_seconds, CELL)
            heatmap_image(grid, frame.width, frame.depth, zones, layout["data"]["cameras"], f"{scenario.name}, {model['name']}: seconds per 25 cm cell").save(
                Path(f"{base}-heatmap.png")
            )
            if recorder:
                _record_floor(recorder, lab, oracle, zones, frame, result.records)
            results.append(result)
    finally:
        if recorder:
            recorder.close()
    folder = day.write(out)
    log(f"wrote {folder}")
    return results


def _track(scenario, start, source, frame, placement, offsets, stride, limit, cache, recorder, zones, params, result, log):
    """Run detection and floor tracking over the scenario. Returns (frames processed, tracks)."""
    truth_run = source == TRUTH
    cams = {c.name: c for c in scenario.cameras}
    if truth_run and not recorder:
        return np.zeros(0, int), []
    outlines = {}
    if recorder:
        to_world = lambda xy: np.asarray(xy) + [frame.left, frame.top]  # noqa: E731  plan -> world
        outlines = {name: projected_outlines(cam, zones, to_world) for name, cam in cams.items()}

    tracker = floor_tracker(scenario.fps, params)
    per_cam = {name: box_tracker() for name in cams}
    use_cache = bool(cache is not None and cache.frames and not recorder)
    frames: list[int] = []

    def frames_iter():
        if use_cache:
            wanted = sorted(cache.frames)
            for f in wanted:
                yield f, None
        else:
            yield from scenario.frames(stride=stride, limit=limit)

    for frame_no, images in frames_iter():
        when = start + timedelta(seconds=frame_no / scenario.fps)
        if truth_run:
            for name, image in images.items():
                recorder.frame_tracks(camera_id(name), when, image, [], outlines[name])
            frames.append(frame_no)
            continue
        if cache is not None and frame_no in cache.frames:
            dets = cache.frames[frame_no]
        else:
            dets = {}
            for name, image in images.items():
                boxes, ms = source.infer(image)
                result.latency_ms.append(ms)
                dets[name] = boxes
            if cache is not None:
                cache.frames[frame_no] = dets
        # A box within 1% of the frame edge holds only part of a person; merge_views joins it to
        # the nearest whole one instead of counting it as someone else (lab.perceive.occupancy).
        people = merge_views(floor_points(dets, cams, frame, placement, offsets=offsets))
        xy = np.array([[p.x, p.y] for p in people]).reshape(-1, 2)
        tracker.update(frame_no, xy, np.array([p.score for p in people]))
        if recorder:
            for name, image in images.items():
                persons = [d for d in dets.get(name, []) if d.label == "person"]
                boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in persons]).reshape(-1, 4)
                outs = per_cam[name].update(frame_no, boxes_to_measurements(boxes), np.array([d.score for d in persons]))
                labeled = [(o.track_id, boxes[o.detection], o.score) for o in outs]
                recorder.frame_tracks(camera_id(name), when, image, labeled, outlines[name])
        frames.append(frame_no)
        if len(frames) % 50 == 0:
            log(f"  frame {frame_no}: {len(people)} people, {len([t for t in tracker.tracks if t.state == 'confirmed'])} tracked")
    if cache is not None and not use_cache:
        cache.save()
    paths = [TrackPath(t.id, np.array(t.frames), np.array(t.positions).reshape(-1, 2), np.array(t.scores)) for t in tracker.all_tracks()]
    return np.array(frames, int), paths


def _record_floor(recorder: AnalyticsRecorder, lab: ZoneAnalytics, oracle: ZoneAnalytics | None, zones: StoreZones, frame: FloorFrame, records: list[dict]) -> None:
    every = max(1, int(round(1.0 / lab.frame_seconds)))  # the heatmap about once a second
    for i, f in enumerate(lab.frames):
        when = lab.time_of(int(f))
        truth = None
        if oracle is not None:
            truth = oracle.xy[oracle.present[:, i], i]
        recorder.floor(when, zones, lab.frame_state(i), truth)
        if i % every == 0 or i == len(lab.frames) - 1:
            grid = occupancy_grid(lab.xy[:, : i + 1], lab.present[:, : i + 1], frame.width, frame.depth, lab.frame_seconds, CELL)
            recorder.heatmap(when, grid, CELL)
    for rec in records:
        recorder.json("/oiss/zone_metrics", datetime.fromisoformat(rec["time"]), rec)
