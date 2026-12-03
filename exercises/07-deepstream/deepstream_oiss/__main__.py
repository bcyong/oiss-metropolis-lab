"""Command line for exercise 7. Run `uv run python -m deepstream_oiss --help`.

  prepare     write the DeepStream configs and plan.json for some testcases (host)
  (gpu.py)    run DeepStream in its container on those testcases (see the README)
  reference   run the same PeopleNet in ONNX Runtime on the same frames, to compare (host)
  adapt       map DeepStream's messages to an OISS store day and write the summary (host)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from lab.detectors.models import (
    PROVIDER_HELP,
    SPECS,
    Detector,
    ProviderUnavailable,
    provider_arg,
)
from lab.perceive.dataset import Scenario
from lab.perceive.occupancy import check_window

from . import configs, report
from .adapter import adapt
from .match import save_reference

ROOT = Path(__file__).resolve().parents[3]  # the repo: data/, models/ and out/ are shared
DATA = ROOT / "data" / "perceive"
# Everything this exercise writes goes under out/07-deepstream/<model>/:
#   deepstream/   configs, plan.json, and what the container writes: payloads/, runs.json, bench.json, gpu.json
#   reference/    exercise 1's detector on the same frames, for the comparison
#   oiss/         the OISS store day (store-layout.json, zone-metrics.jsonl, shopper-paths.jsonl, manifest.json)
#   mcap/         one Foxglove recording per testcase, with --mcap
#   reports/      summary.md and one report per testcase
OUT = ROOT / "out" / "07-deepstream"
DEFAULT_START = "2026-11-17T09:00:00-08:00"
MODEL = "peoplenet"  # the PeopleNet exercise 1 runs; its NGC download is built for DeepStream


def window_seconds(text: str) -> int:
    try:
        return check_window(int(text))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m deepstream_oiss", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("prepare", help="write the DeepStream configs and plan.json")
    a.add_argument("scenarios", nargs="+", help="testcase folder names, such as 006_site03_tracks")
    a.add_argument("--precision", choices=["auto", "int8", "fp16", "fp32"], default="auto",
                   help="TensorRT precision; auto is INT8 when the model's calibration file is there, else FP16")
    a.add_argument("--threshold", type=float, default=0.4, help="person score cut-off, as exercise 1's default")
    a.add_argument("--data", type=Path, default=DATA)
    a.add_argument("--out", type=Path, default=OUT / MODEL)

    r = sub.add_parser("reference", help="run PeopleNet in ONNX Runtime on the same frames, for the comparison")
    r.add_argument("scenarios", nargs="+")
    r.add_argument("--provider", type=provider_arg, default="cpu", help=PROVIDER_HELP)
    r.add_argument("--stride", type=int, default=5, help="use every Nth frame (every frame takes longer)")
    r.add_argument("--limit", type=int, help="stop after this many frames per testcase")
    r.add_argument("--data", type=Path, default=DATA)
    r.add_argument("--out", type=Path, default=OUT / MODEL)

    d = sub.add_parser("adapt", help="map DeepStream's messages to an OISS store day and write reports/summary.md")
    d.add_argument("scenarios", nargs="+")
    d.add_argument("--data", type=Path, default=DATA)
    d.add_argument("--out", type=Path, default=OUT / MODEL)
    d.add_argument("--start", default=DEFAULT_START, help="lab-day time of the first testcase's first frame")
    d.add_argument("--window", type=window_seconds, default=60, help="seconds per ZoneMetric window; must divide an hour")
    d.add_argument("--zones", type=Path, help="a folder of <scene>.zones.json files, such as exercise 1's zones/; default one sales-floor zone")
    d.add_argument("--mcap", action="store_true", help="also record frames, DeepStream's boxes and the records for Foxglove, to <out>/mcap")

    args = p.parse_args(argv)
    scenarios = [Scenario(args.data, name) for name in args.scenarios]
    spec = SPECS[MODEL]

    if args.cmd == "prepare":
        plan = configs.prepare(scenarios, spec, args.out / "deepstream", ROOT, args.precision, args.threshold)
        body = json.loads(plan.read_text())
        cams = sum(len(s["cameras"]) for s in body["scenarios"])
        print(f"{plan}: {len(body['scenarios'])} testcases, {cams} camera videos, {body['model']['precision'].upper()}")
        print("Next, in the DeepStream container (see the README): bash exercises/07-deepstream/gpu.sh all")
        return 0

    if args.cmd == "reference":
        try:
            detector = Detector(spec, args.provider)
        except ProviderUnavailable as e:
            p.error(str(e))
        for scenario in scenarios:
            frames: dict[str, dict[int, list]] = {c.name: {} for c in scenario.cameras}
            ms = []
            t0 = time.monotonic()
            for frame_no, images in scenario.frames(stride=args.stride, limit=args.limit):
                for name, image in images.items():
                    boxes, took = detector.infer(image)
                    ms.append(took)
                    frames[name][frame_no] = [b for b in boxes if b.label == "person"]
            meta = {"model": spec.provenance, "provider": args.provider, "stride": args.stride,
                    "msPerImage": round(sum(ms) / len(ms), 2) if ms else None, "seconds": round(time.monotonic() - t0, 1)}
            path = args.out / "reference" / f"{scenario.name}.json"
            save_reference(path, frames, meta)
            print(f"{scenario.name}: {len(ms)} images, {meta['msPerImage']} ms each on {args.provider}: {path}")
        return 0

    folder = args.out / "deepstream"
    plan = json.loads((folder / "plan.json").read_text()) if (folder / "plan.json").exists() else {}
    model = {"name": spec.name, "version": spec.version}
    results = adapt(
        scenarios,
        folder,
        args.out,
        datetime.fromisoformat(args.start),
        model=model,
        zones_dir=args.zones,
        window=args.window,
        reference_dir=args.out / "reference",
        mcap=args.out / "mcap" if args.mcap else None,
    )
    gpu = _json(folder / "gpu.json")
    bench = _json(folder / "bench.json")
    runs = [json.loads(line) for line in (folder / "runs.json").read_text().splitlines() if line.strip()] if (folder / "runs.json").exists() else []
    path = report.write(args.out, report.summary(results, plan, gpu or {}, bench, runs))
    print(f"summary: {path}")
    return 0


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


if __name__ == "__main__":
    raise SystemExit(main())
