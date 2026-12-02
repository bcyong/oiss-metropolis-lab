"""Command line for exercise 2. Run `uv run python -m tracking_zones --help`."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from lab.detectors.ignore import IgnoreZones
from lab.detectors.models import PROVIDER_HELP, SPECS, Detector, ProviderUnavailable, provider_arg
from lab.detectors.views import parse_rotations, with_views
from lab.perceive.occupancy import Placement
from lab.perceive.offsets import FloorOffsets
from lab.perceive.dataset import Scenario
from lab.perceive.store import FloorFrame, layout_record

from .floorplan import plan_image
from .mqtt import Publisher, parse_target
from .pipeline import TRUTH, run, truth_paths
from .tracker import TrackerParams
from .zones import ZONES_DIR, load, zones_path

ROOT = Path(__file__).resolve().parents[3]  # the repo: data/, models/ and out/ are shared
OUT = ROOT / "out" / "02-tracking-zones"  # everything this exercise writes
RECORD = "default"  # --mcap with no folder: record to <out>/mcap
DATA = ROOT / "data" / "perceive"
DEFAULT_START = "2026-11-17T09:00:00-08:00"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tracking_zones", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan", help="draw the floor plan with where shoppers walk, to help draw zones")
    pl.add_argument("scenarios", nargs="+")
    pl.add_argument("--data", type=Path, default=DATA)
    pl.add_argument("--zones-dir", type=Path, default=ZONES_DIR)
    pl.add_argument("--out", type=Path, default=OUT / "plan")

    r = sub.add_parser("run", help="track shoppers in Perceive scenarios and write ZoneMetric records")
    r.add_argument("scenarios", nargs="+", help="testcase folder names, such as 006_site03_tracks")
    r.add_argument("--model", choices=sorted(SPECS), default="peoplenet", help="the person detector; peoplenet-transformer is recommended")
    r.add_argument("--provider", type=provider_arg, default="cpu", help=PROVIDER_HELP)
    r.add_argument("--threshold", type=float, help="person score cut-off (the model's own by default)")
    r.add_argument("--letterbox", action="store_true", help="pad frames to the model's shape instead of stretching them")
    r.add_argument("--rotations", type=parse_rotations, default=(0,), help="also detect on turned frames, such as 0,90,180,270")
    r.add_argument("--truth", action="store_true", help="use the dataset's own tracks instead of a detector and the tracker")
    r.add_argument("--ignore", type=Path, help="drop person boxes in this file's ignore zones (from exercise 1's ignore command)")
    r.add_argument("--offsets", type=Path, help="move each camera's floor points by the steps in this file (from exercise 1's align command)")
    r.add_argument("--data", type=Path, default=DATA)
    r.add_argument("--zones-dir", type=Path, default=ZONES_DIR)
    r.add_argument("--out", type=Path, help="default out/02-tracking-zones/<model>, or out/02-tracking-zones/truth")
    r.add_argument("--start", default=DEFAULT_START, help="lab-day time of the first scenario's first frame")
    r.add_argument("--mcap", nargs="?", const=RECORD, help="also record frames, tracks, zones and the heatmap for Foxglove, one file per testcase, to <out>/mcap or the folder given")
    r.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    r.add_argument("--limit", type=int, help="stop after this many frames per scenario")
    r.add_argument("--window", type=int, default=1, help="ZoneMetric window in minutes")
    r.add_argument("--anchor", choices=["center", "bottom"], default="center")
    r.add_argument("--height", type=float, default=0.9, help="meters above the floor the anchor is taken to be")
    r.add_argument("--gate", type=float, default=1.0, help="meters a shopper may move between frames and keep a track")
    r.add_argument("--max-lost", type=float, default=2.0, help="seconds a track coasts unseen before it ends")
    r.add_argument("--no-cache", action="store_true", help="run the detector even if its boxes were saved")
    r.add_argument("--mqtt", metavar="HOST[:PORT]", help="also publish each record to this MQTT broker")

    args = p.parse_args(argv)
    try:
        return _plan(args) if args.cmd == "plan" else _run(args)
    except (FileNotFoundError, ValueError, ConnectionError, ProviderUnavailable) as e:
        print(f"error: {e}")
        return 2


def _plan(args) -> int:
    scenarios = [Scenario(args.data, n) for n in args.scenarios]
    s = scenarios[0]
    frame = FloorFrame.from_bounds(s.floor_bounds)
    zones = load(s.scene_key, frame, args.zones_dir)
    layout = layout_record(s, datetime.fromisoformat(DEFAULT_START), args.zones_dir)
    paths = [p.xy for sc in scenarios for p in truth_paths(sc, frame)]
    out = plan_image(frame.width, frame.depth, zones, layout["data"]["cameras"], paths, f"{s.scene_key}: {frame.width:.1f} x {frame.depth:.1f} m, {len(paths)} true tracks").save(args.out / f"{s.scene_key}.png")
    path = zones_path(s.scene_key, args.zones_dir)
    print(f"wrote {out}")
    print(f"floor: {frame.width:.2f} m east by {frame.depth:.2f} m north, origin at the southwest corner")
    if paths:
        ends = np.array([[p[0], p[-1]] for p in paths]).reshape(-1, 2)
        print(f"track starts and ends: x {ends[:, 0].min():.1f} to {ends[:, 0].max():.1f}, y {ends[:, 1].min():.1f} to {ends[:, 1].max():.1f}")
    print(f"zones file: {path} ({'found' if path.exists() else 'not there yet; the store has one sales-floor zone'})")
    if not path.exists():
        draft = args.out / f"{s.scene_key}.zones.json"
        draft.write_text(json.dumps(starter(frame.width, frame.depth), indent=2) + "\n")
        print(f"starter zones file: {draft}")
        print("  its zones are placeholders: move them to match the picture, then copy it to the zones file")
    return 0


def starter(w: float, d: float) -> dict:
    """A zones file to edit: an entrance strip on the south edge with its line, two aisles,
    and a checkout line. The positions are placeholders, not the real site's layout."""
    w, d = round(w, 2), round(d, 2)
    box = lambda x0, y0, x1, y1: [{"x": x0, "y": y0}, {"x": x1, "y": y0}, {"x": x1, "y": y1}, {"x": x0, "y": y1}]  # noqa: E731
    third = round(w / 3, 2)
    return {
        "zones": [
            {"id": "entrance", "name": "Entrance", "kind": "entrance", "polygon": box(0, 0, third, 1.5)},
            {"id": "aisle-01", "name": "Aisle 1", "kind": "aisle", "polygon": box(0, 1.5, round(w / 2, 2), d)},
            {"id": "aisle-02", "name": "Aisle 2", "kind": "aisle", "polygon": box(round(w / 2, 2), 1.5, w, d)},
            {"id": "front-end", "name": "Front end", "kind": "front_end", "polygon": box(third, 0, w, 1.5)},
        ],
        "lines": [{"id": "front-door", "zone": "entrance", "from": {"x": 0, "y": 0.3}, "to": {"x": third, "y": 0.3}}],
        "queues": [{"zone": "front-end", "service": box(round(w - 1.0, 2), 0, w, 1.5), "minSeconds": 5}],
    }


def _run(args) -> int:
    scenarios = [Scenario(args.data, name) for name in args.scenarios]
    if args.truth:
        source, key = TRUTH, TRUTH
        print("source: the dataset's ground-truth tracks")
    else:
        source = with_views(
            Detector(SPECS[args.model], args.provider, threshold=args.threshold),
            letterbox=args.letterbox,
            rotations=args.rotations,
        )
        key = args.model
        print(f"{source.spec.name} on {', '.join(source.providers)}")
    fps = scenarios[0].fps
    params = TrackerParams(first_gate=args.gate, max_lost=int(round(args.max_lost * fps)))
    out = args.out or OUT / key
    mcap = out / "mcap" if args.mcap == RECORD else Path(args.mcap) if args.mcap else None
    publisher = Publisher(*parse_target(args.mqtt)) if args.mqtt else None
    try:
        results = run(
            scenarios,
            source,
            out,
            datetime.fromisoformat(args.start),
            mcap=mcap,
            stride=args.stride,
            limit=args.limit,
            placement=Placement(args.anchor, args.height),
            ignore=IgnoreZones.load(args.ignore) if args.ignore and not args.truth else None,
            offsets=FloorOffsets.load(args.offsets) if args.offsets else None,
            zones_dir=args.zones_dir,
            cache_dir=None if args.no_cache else OUT / "cache",
            params=params,
            publisher=publisher,
            minutes=args.window,
        )
    finally:
        if publisher:
            print(f"published {publisher.sent} records to {args.mqtt}")
            publisher.close()
    for res in results:
        line = f"{res.name}: {res.frames} frames, {res.tracks} tracks, {len(res.records)} ZoneMetric records"
        if res.latency_ms:
            line += f", {sum(res.latency_ms) / len(res.latency_ms):.1f} ms per image"
        if res.tracking:
            line += f", MOTA {res.tracking['MOTA']}, IDF1 {res.tracking['IDF1']}"
        if res.kpis and res.kpis.get("meanAbsoluteError"):
            line += ", MAE " + ", ".join(f"{k} {v}" for k, v in res.kpis["meanAbsoluteError"].items())
        print(line)
    print(f"output: {out} (OISS records in oiss/, scores and heatmaps in reports/" + (", recordings in mcap/)" if mcap == out / "mcap" else ")"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
