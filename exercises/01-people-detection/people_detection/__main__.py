"""Command line for exercise 1. Run `uv run python -m people_detection --help`."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .bench import bench, frames_for_bench, markdown as bench_markdown
from lab.detectors.models import SPECS, Detector, describe
from lab.perceive.occupancy import Placement
from lab.perceive.dataset import Scenario
from .pipeline import run

ROOT = Path(__file__).resolve().parents[3]  # the repo: data/, models/ and out/ are shared
DATA = ROOT / "data" / "perceive"
DEFAULT_START = "2026-11-17T09:00:00-08:00"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m people_detection", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("inspect", help="print a model's input and output tensors (what Netron shows)")
    i.add_argument("model", choices=sorted(SPECS))

    r = sub.add_parser("run", help="detect people in Perceive scenarios and write ZoneMetric records")
    r.add_argument("scenarios", nargs="+", help="testcase folder names, such as 006_site03_tracks")
    r.add_argument("--model", choices=sorted(SPECS), default="peoplenet")
    r.add_argument("--provider", choices=["cpu", "coreml", "cuda"], default="cpu")
    r.add_argument("--threshold", type=float, help="person score cut-off (PeopleNet's default is 0.4)")
    r.add_argument("--data", type=Path, default=DATA)
    r.add_argument("--out", type=Path, help="default out/<model>")
    r.add_argument("--start", default=DEFAULT_START, help="lab-day time of the first scenario's first frame")
    r.add_argument("--mcap", type=Path, help="also record frames and boxes to this MCAP file")
    r.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    r.add_argument("--limit", type=int, help="stop after this many frames per scenario")
    r.add_argument("--anchor", choices=["center", "bottom"], default="center")
    r.add_argument("--height", type=float, default=0.9, help="meters above the floor the anchor is taken to be")

    b = sub.add_parser("bench", help="time each model on each execution provider")
    b.add_argument("scenario")
    b.add_argument("--models", default="peoplenet,peoplenet-transformer")
    b.add_argument("--providers", default="cpu,coreml")
    b.add_argument("--frames", type=int, default=60)
    b.add_argument("--data", type=Path, default=DATA)
    b.add_argument("--out", type=Path, default=ROOT / "out" / "reports" / "latency.md")

    args = p.parse_args(argv)
    try:
        return _run(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}")
        return 2


def _run(args) -> int:
    if args.cmd == "inspect":
        print(describe(SPECS[args.model]))
        return 0

    if args.cmd == "run":
        scenarios = [Scenario(args.data, name) for name in args.scenarios]
        detector = Detector(SPECS[args.model], args.provider, threshold=args.threshold)
        print(f"{detector.spec.name} on {', '.join(detector.providers)}")
        out = args.out or ROOT / "out" / args.model
        results = run(
            scenarios,
            detector,
            out,
            datetime.fromisoformat(args.start),
            mcap=args.mcap,
            stride=args.stride,
            limit=args.limit,
            placement=Placement(args.anchor, args.height),
        )
        for res in results:
            ms = sum(res.latency_ms) / max(len(res.latency_ms), 1)
            line = f"{res.name}: {res.frames} frames, {len(res.records)} ZoneMetric records, {ms:.1f} ms per image"
            if res.score:
                line += f", F1 {res.score['f1']}, count MAE " + ", ".join(
                    f"{z} {v['countMAE']}" for z, v in res.score["zones"].items()
                )
            print(line)
        return 0

    scenario = Scenario(args.data, args.scenario)
    images = frames_for_bench(scenario, args.frames)
    rows = bench(images, args.models.split(","), args.providers.split(","))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(bench_markdown(rows))
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    print(bench_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
