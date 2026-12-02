"""Command line for exercise 1. Run `uv run python -m people_detection --help`."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .align import align, learn_offsets, markdown as align_markdown, steps_markdown
from lab.perceive.offsets import FloorOffsets
from .bench import bench, frames_for_bench, markdown as bench_markdown
from lab.detectors.ignore import (
    GROUP_IOU,
    MIN_PART_SHARE,
    MIN_SHARE,
    IgnoreZones,
    boxes_from_json,
    boxes_to_json,
    detect_frames,
    learn,
    parse_zone,
    with_drawn,
)
from lab.detectors.models import PROVIDER_HELP, SPECS, Detector, ProviderUnavailable, describe, provider_arg
from lab.detectors.views import parse_rotations, with_views
from lab.perceive.occupancy import Placement, check_window
from lab.perceive.dataset import Scenario
from .pipeline import run
from .truth import markdown as truth_markdown, summarize as summarize_truth
from .sweep import markdown as sweep_markdown
from .sweep import sweep

ROOT = Path(__file__).resolve().parents[3]  # the repo: data/, models/ and out/ are shared
DATA = ROOT / "data" / "perceive"
# Everything this exercise writes goes under out/01-people-detection/<model>/:
#   oiss/      the OISS store day (store-layout.json, zone-metrics.jsonl, manifest.json)
#   mcap/      one Foxglove recording per testcase, with its layout beside it
#   reports/   scores against the ground truth, and align and sweep reports
#   ignore/, offsets/   what the ignore and align commands learn
OUT = ROOT / "out" / "01-people-detection"
RECORD = "default"  # --mcap with no folder: record to <out>/mcap
DEFAULT_START = "2026-11-17T09:00:00-08:00"


def window_seconds(text: str) -> int:
    try:
        return check_window(int(text))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m people_detection", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("inspect", help="print a model's input and output tensors (what Netron shows)")
    i.add_argument("model", choices=sorted(SPECS))

    r = sub.add_parser("run", help="detect people in Perceive scenarios and write ZoneMetric records")
    r.add_argument("scenarios", nargs="+", help="testcase folder names, such as 006_site03_tracks")
    r.add_argument("--model", choices=sorted(SPECS), default="peoplenet")
    r.add_argument("--provider", type=provider_arg, default="cpu", help=PROVIDER_HELP)
    r.add_argument("--threshold", type=float, help="person score cut-off (PeopleNet's default is 0.4)")
    r.add_argument("--letterbox", action="store_true", help="pad frames to the model's shape instead of stretching them")
    r.add_argument("--rotations", type=parse_rotations, default=(0,), help="also detect on turned frames, such as 0,90,180,270")
    r.add_argument("--data", type=Path, default=DATA)
    r.add_argument("--out", type=Path, help="default out/01-people-detection/<model>")
    r.add_argument("--start", default=DEFAULT_START, help="lab-day time of the first scenario's first frame")
    r.add_argument("--mcap", nargs="?", const=RECORD, help="also record frames and boxes for Foxglove, one file per testcase, to <out>/mcap or the folder given")
    r.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    r.add_argument("--window", type=window_seconds, default=60, help="seconds per ZoneMetric window; must divide an hour, such as 10, 30 or 60")
    r.add_argument("--limit", type=int, help="stop after this many frames per scenario")
    r.add_argument("--anchor", choices=["center", "bottom"], default="center")
    r.add_argument("--height", type=float, default=0.9, help="meters above the floor the anchor is taken to be")
    r.add_argument("--ignore", type=Path, help="drop person boxes in this file's ignore zones (from the ignore command)")
    r.add_argument("--offsets", type=Path, help="move each camera's floor points by the steps in this file (from the align command)")

    g = sub.add_parser("ignore", help="learn each camera's ignore zones: spots where boxes stay put through the whole clip")
    g.add_argument("scenario")
    g.add_argument("--model", choices=sorted(SPECS), default="peoplenet")
    g.add_argument("--provider", type=provider_arg, default="cpu", help=PROVIDER_HELP)
    g.add_argument("--threshold", type=float, help="use the same detection flags as the runs the zones are for")
    g.add_argument("--letterbox", action="store_true")
    g.add_argument("--rotations", type=parse_rotations, default=(0,))
    g.add_argument("--data", type=Path, default=DATA)
    g.add_argument("--stride", type=int, default=5, help="look at every Nth frame of the whole clip")
    g.add_argument("--limit", type=int, help="stop after this many frames (the default reads the whole clip)")
    g.add_argument("--min-share", type=float, default=MIN_SHARE, help="share of frames a spot needs a box in")
    g.add_argument("--min-part-share", type=float, default=MIN_PART_SHARE, help="share it needs in each quarter of the clip (default: once)")
    g.add_argument("--group-iou", type=float, default=GROUP_IOU, help="how alike two boxes are to count as one spot")
    g.add_argument(
        "--zone",
        dest="zones",
        action="append",
        type=parse_zone,
        default=[],
        metavar="CAMERA:x1,y1,x2,y2",
        help="add a zone by hand, in image pixels, such as a near miss that is not a person; repeat for more",
    )
    g.add_argument("--from-boxes", type=Path, help="learn again from a saved .boxes.json, without running the detector")
    g.add_argument("--out", type=Path, help="default out/01-people-detection/<model>/ignore/<scenario>.json, with the boxes beside it")

    w = sub.add_parser("sweep", help="score thresholds, letterboxing and rotations against ground truth")
    w.add_argument("scenario")
    w.add_argument("--model", choices=sorted(SPECS), default="peoplenet")
    w.add_argument("--provider", type=provider_arg, default="cpu", help=PROVIDER_HELP)
    w.add_argument("--data", type=Path, default=DATA)
    w.add_argument("--limit", type=int, default=30, help="frames per setting")
    w.add_argument("--thresholds", default="0.4,0.2,0.1")
    w.add_argument("--start", default=DEFAULT_START)
    w.add_argument("--out", type=Path, help="default out/01-people-detection/<model>/reports/sweep-<scenario>.md")
    w.add_argument("--ignore", type=Path, help="drop person boxes in this file's ignore zones")

    b = sub.add_parser("bench", help="time each model on each execution provider")
    b.add_argument("scenario")
    b.add_argument("--models", default="peoplenet,peoplenet-transformer")
    b.add_argument(
        "--providers",
        default="cpu,coreml" if sys.platform == "darwin" else "cpu,cuda",
        help="comma-separated: cpu, coreml on a Mac, cuda or cuda:<gpu>",
    )
    b.add_argument("--frames", type=int, default=60)
    b.add_argument("--data", type=Path, default=DATA)
    b.add_argument("--out", type=Path, default=OUT / "reports" / "latency.md")

    t = sub.add_parser("truth", help="list a testcase's ground-truth tracks and the shoppers they put on the floor, frame by frame")
    t.add_argument("scenarios", nargs="+")
    t.add_argument("--data", type=Path, default=DATA)

    a = sub.add_parser("align", help="check each camera is in step and in place: score its own points with its frames shifted")
    a.add_argument("scenario")
    a.add_argument("--model", choices=sorted(SPECS), default="peoplenet")
    a.add_argument("--provider", type=provider_arg, default="cpu", help=PROVIDER_HELP)
    a.add_argument("--threshold", type=float)
    a.add_argument("--frames", type=int, default=45)
    a.add_argument("--stride", type=int, default=1, help="use every Nth frame, to cover more of a long clip")
    a.add_argument("--max-shift", type=int, default=15, help="frames to shift each way (15 is one second)")
    a.add_argument("--data", type=Path, default=DATA)
    a.add_argument("--ignore", type=Path, help="drop person boxes in this file's ignore zones")
    a.add_argument("--out", type=Path, help="default out/01-people-detection/<model>/reports/align-<scenario>.md")
    a.add_argument("--camera", help="also list this camera's points frame by frame, with each one's step to the truth")
    a.add_argument("--offsets", type=Path, help="apply these steps first, to check a correction learned on another clip")
    a.add_argument("--save-offsets", type=Path, help="default out/01-people-detection/<model>/offsets/<scenario>.json; not written when --offsets is given")

    args = p.parse_args(argv)
    try:
        return _run(args)
    except (FileNotFoundError, ValueError, ProviderUnavailable) as e:
        print(f"error: {e}")
        return 2


def _run(args) -> int:
    if args.cmd == "inspect":
        print(describe(SPECS[args.model]))
        return 0

    if args.cmd == "run":
        scenarios = [Scenario(args.data, name) for name in args.scenarios]
        detector = with_views(
            Detector(SPECS[args.model], args.provider, threshold=args.threshold),
            letterbox=args.letterbox,
            rotations=args.rotations,
        )
        print(f"{detector.spec.name} on {', '.join(detector.providers)}")
        out = args.out or OUT / args.model
        mcap = out / "mcap" if args.mcap == RECORD else Path(args.mcap) if args.mcap else None
        results = run(
            scenarios,
            detector,
            out,
            datetime.fromisoformat(args.start),
            mcap=mcap,
            stride=args.stride,
            limit=args.limit,
            placement=Placement(args.anchor, args.height),
            ignore=IgnoreZones.load(args.ignore) if args.ignore else None,
            offsets=FloorOffsets.load(args.offsets) if args.offsets else None,
            window=args.window,
        )
        for res in results:
            ms = sum(res.latency_ms) / max(len(res.latency_ms), 1)
            line = f"{res.name}: {res.frames} frames, {len(res.records)} ZoneMetric records, {ms:.1f} ms per image"
            if res.score:
                line += f", F1 {res.score['f1']}, count MAE " + ", ".join(
                    f"{z} {v['countMAE']}" for z, v in res.score["zones"].items()
                )
            print(line)
        print(f"output: {out} (OISS records in oiss/, scores in reports/" + (", recordings in mcap/)" if mcap == out / "mcap" else ")"))
        return 0

    if args.cmd == "truth":
        for name in args.scenarios:
            print(truth_markdown(summarize_truth(Scenario(args.data, name))))
        return 0

    if args.cmd == "align":
        scenario = Scenario(args.data, args.scenario)
        detector = Detector(SPECS[args.model], args.provider, threshold=args.threshold)
        print(f"{detector.spec.name} on {', '.join(detector.providers)}")
        rows = align(
            scenario,
            detector,
            frames=args.frames,
            max_shift=args.max_shift,
            stride=args.stride,
            ignore=IgnoreZones.load(args.ignore) if args.ignore else None,
            offsets=FloorOffsets.load(args.offsets) if args.offsets else None,
        )
        suffix = "-corrected" if args.offsets else ""
        out = args.out or OUT / args.model / "reports" / f"align-{args.scenario}{suffix}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        text = align_markdown(args.scenario, detector.spec.name, args.frames, rows)
        if args.camera:
            row = next((r for r in rows if r["camera"] == args.camera), None)
            if row is None:
                raise ValueError(f"no camera {args.camera} in {args.scenario}")
            text += "\n" + steps_markdown(row)
        out.write_text(text)
        out.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
        print(text)
        print(f"wrote {out}")
        if not args.offsets:
            learned = learn_offsets(rows, args.scenario)
            saved = args.save_offsets or OUT / args.model / "offsets" / f"{args.scenario}.json"
            learned.save(saved)
            fixes = ", ".join(f"{c} by {dx:+.2f}, {dy:+.2f} m" for c, (dx, dy) in sorted(learned.steps.items()))
            print(f"wrote {saved}: " + (f"corrects {fixes}" if fixes else "no camera needs a correction"))
        return 0

    if args.cmd == "sweep":
        scenario = Scenario(args.data, args.scenario)
        if scenario.ground_truth is None:
            raise ValueError(f"{args.scenario} has no ground truth to score against")
        print(f"sweeping {SPECS[args.model].name} on {args.provider} over {args.limit or 'all'} frames of {args.scenario}")
        rows = sweep(
            scenario,
            args.model,
            args.provider,
            datetime.fromisoformat(args.start),
            limit=args.limit,
            thresholds=tuple(float(t) for t in args.thresholds.split(",")),
            ignore=IgnoreZones.load(args.ignore) if args.ignore else None,
        )
        out = args.out or OUT / args.model / "reports" / f"sweep-{args.scenario}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        text = sweep_markdown(args.scenario, SPECS[args.model].name, args.limit, rows)
        out.write_text(text)
        out.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
        print(text)
        print(f"wrote {out}")
        return 0

    if args.cmd == "ignore":
        scenario = Scenario(args.data, args.scenario)
        out = args.out or OUT / args.model / "ignore" / f"{args.scenario}.json"
        saved = out.with_suffix(".boxes.json")
        if args.from_boxes:
            seen = boxes_from_json(json.loads(args.from_boxes.read_text()))
            print(f"learning ignore zones for {args.scenario} from the {len(seen)} frames in {args.from_boxes}")
        else:
            detector = with_views(
                Detector(SPECS[args.model], args.provider, threshold=args.threshold),
                letterbox=args.letterbox,
                rotations=args.rotations,
            )
            print(
                f"learning ignore zones for {args.scenario}: {detector.spec.name} on "
                f"{', '.join(detector.providers)}, every {args.stride} frames"
            )
            frames = (images for _, images in scenario.frames(stride=args.stride, limit=args.limit))
            seen = detect_frames(detector, frames, log=print)
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(boxes_to_json(seen)) + "\n")
        zones = learn(seen, group_iou=args.group_iou, min_share=args.min_share, min_part_share=args.min_part_share)
        zones = with_drawn(zones, args.zones)
        zones.save(out)
        print(zones.note)
        for cam in sorted(c.name for c in scenario.cameras):
            found = zones.for_camera(cam)
            print(f"  {cam}: {len(found) or 'no'} zone{'' if len(found) == 1 else 's'}")
            for z in found:
                how = "drawn by hand" if z.source == "drawn" else f"{z.share:.0%} of frames, score {z.score}"
                print(f"    zone ({z.x1:.0f}, {z.y1:.0f}) to ({z.x2:.0f}, {z.y2:.0f}): {how}")
            for g in zones.near_misses.get(cam, []):
                x1, y1, x2, y2 = g["box"]
                parts = "/".join(f"{v:.0%}" for v in g["partShares"])
                print(
                    f"    near miss ({x1:.0f}, {y1:.0f}) to ({x2:.0f}, {y2:.0f}): {g['share']:.0%} of frames "
                    f"({parts} by quarter), score {g['score']}"
                )
        print(f"wrote {out}" + ("" if args.from_boxes else f" and {saved}"))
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
