"""Command line for exercise 4. Run `uv run python -m shelf --help`."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from . import detectors, embed, pipeline, planogram, scale
from .dataset import load_shelves, load_sku110k
from .detectors import parse_detections, zip_json

ROOT = Path(__file__).resolve().parents[3]
SHELVES = ROOT / "data" / "supermarket-shelves"
SKU = ROOT / "data" / "sku110k"
DEFAULT_START = "2026-11-17T07:00:00-08:00"
OUT = ROOT / "out" / "04-shelf"  # everything this exercise writes
RECORD = "default"  # --mcap with no folder: record to <out>/mcap


def _detector_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--detector", choices=detectors.DETECTORS, default="labels")
    p.add_argument("--threshold", type=float, help="detector score threshold sent to the API")
    p.add_argument("--prompt", default=detectors.DEFAULT_PROMPT, help="NV Grounding DINO text prompt, classes split by ' . '")
    p.add_argument("--box-format", choices=["auto", "xyxy", "xywh", "cxcywh"], default="auto")
    p.add_argument("--min-score", type=float, default=0.3, help="drop detections below this score")
    p.add_argument("--cache", type=Path, default=OUT / "cache", help="where raw API answers are kept")


def _make_detector(args) -> detectors.Detector:
    kw = {"box_format": args.box_format} if args.detector != "labels" else {}
    if args.detector == "grounding-dino":
        kw["prompt"] = args.prompt
    if args.threshold is not None and args.detector != "labels":
        kw["threshold"] = args.threshold
    return detectors.make(args.detector, args.cache, **kw)


# A photo whose price tags give a usable planogram: enough facings, and most of them with
# products in them. Photos with few tags, or tags the shelf grouping reads badly (most
# facings come out empty), aren't picked by default; name them to run them anyway.
MIN_FACINGS = 8
MAX_EMPTY = 0.25


def usable(fx: planogram.Fixture) -> bool:
    empty = sum(1 for f in fx.facings if f.units == 0)
    return len(fx.facings) >= MIN_FACINGS and empty <= MAX_EMPTY * len(fx.facings)


def _pick(photos, wanted: list[str], count: int):
    if not wanted:
        plan = planogram.build(photos)
        return [p for p, fx in zip(photos, plan.fixtures) if usable(fx)][:count]
    by_name = {p.name: p for p in photos}
    picked = []
    for w in wanted:
        if w in by_name:
            picked.append(by_name[w])
        elif w.isdigit() and int(w) < len(photos):
            picked.append(photos[int(w)])
        else:
            raise ValueError(f"no photo named {w}; `python -m shelf info` lists them")
    return picked


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m shelf", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("info", help="list the shelf photos and the planogram each one gives")
    i.add_argument("--data", type=Path, default=SHELVES)

    r = sub.add_parser("run", help="check shelf photos against the planogram and write OISS records")
    r.add_argument("photos", nargs="*", help="photo names or indexes from `info` (default: the first --count marked usable)")
    r.add_argument("--count", type=int, default=5)
    r.add_argument("--data", type=Path, default=SHELVES)
    r.add_argument("--embedder", choices=embed.EMBEDDERS, default="color")
    r.add_argument("--provider", choices=["cpu", "coreml", "cuda"], default="cpu", help="ONNX Runtime provider for retail-recognition")
    r.add_argument("--swap", nargs=2, metavar="FACING", help="swap the items of two facings on one photo to test misplaced_item")
    r.add_argument("--out", type=Path, help="output folder (default out/04-shelf/<detector>)")
    r.add_argument("--start", default=DEFAULT_START, help="time of the first look")
    r.add_argument("--mcap", nargs="?", const=RECORD, help="also record the looks, boxes and facings for Foxglove, with a layout beside it, to <out>/mcap or the folder given")
    _detector_args(r)

    g = sub.add_parser("gaps", help="run gap detection over SKU-110K's test split")
    g.add_argument("--data", type=Path, default=SKU)
    g.add_argument("--limit", type=int, default=100, help="images to use (the test split has 2,936)")
    g.add_argument("--factor", type=float, default=1.0, help="a gap is wider than this many median product widths")
    g.add_argument("--out", type=Path, help="output folder (default out/04-shelf/<detector>); the reports go in its reports/")
    _detector_args(g)

    m = sub.add_parser("inspect", help="print NVIDIA Retail Object Recognition's input and output tensors")
    m.add_argument("--provider", choices=["cpu", "coreml", "cuda"], default="cpu")

    w = sub.add_parser("raw", help="show what a cached hosted-API answer holds, and the boxes read from it")
    w.add_argument("zip", type=Path)
    w.add_argument("--width", type=int, default=1600)
    w.add_argument("--height", type=int, default=1200)
    w.add_argument("--box-format", choices=["auto", "xyxy", "xywh", "cxcywh"], default="auto")

    args = p.parse_args(argv)
    try:
        return _run(args)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}")
        return 2


def _run(args) -> int:
    if args.cmd == "info":
        photos = load_shelves(args.data)
        plan = planogram.build(photos)
        ok = sum(usable(fx) for fx in plan.fixtures)
        print(f"{len(photos)} photos in {args.data}, {ok} marked * usable (at least {MIN_FACINGS} facings, "
              f"at most {MAX_EMPTY:.0%} of them with no product); `run` takes these unless you name photos")
        for idx, (ph, fx) in enumerate(zip(photos, plan.fixtures)):
            empty = sum(1 for f in fx.facings if f.units == 0)
            print(
                f"{'*' if usable(fx) else ' '}{idx:3d} {ph.name}: {ph.width}x{ph.height}, {len(ph.products)} products, {len(ph.prices)} price tags"
                f" -> {fx.levels} shelves, {len(fx.facings)} facings, {empty} with no product"
            )
        return 0

    if args.cmd == "run":
        photos = _pick(load_shelves(args.data), args.photos, args.count)
        det = _make_detector(args)
        emb = embed.make(args.embedder, args.provider)
        out = args.out or OUT / det.name
        mcap = out / "mcap" if args.mcap == RECORD else Path(args.mcap) if args.mcap else None
        res = pipeline.run(
            photos, det, emb, out, datetime.fromisoformat(args.start),
            swap_pair=tuple(args.swap) if args.swap else None, mcap=mcap, min_score=args.min_score,
        )
        s = pipeline.summary(res)
        print(json.dumps(s, indent=2))
        print(f"wrote {res.day} ({res.observations} ShelfObservation, {res.evidence} Evidence)")
        print(f"report {res.report}")
        if mcap is not None:
            print(f"recording: {mcap / pipeline.RECORDING} (Foxglove layout: {pipeline.LAYOUT})")
        print(f"output: {out} (OISS records in oiss/, the report, images and planogram in reports/"
              + (", recordings in mcap/)" if mcap == out / "mcap" else ")"))
        return 0

    if args.cmd == "gaps":
        photos = load_sku110k(args.data, "test", args.limit)
        det = _make_detector(args)
        reports = (args.out or OUT / det.name) / "reports"
        res = scale.run(photos, det, reports, args.factor, args.min_score)
        print(scale.markdown(res))
        print(f"reports: {reports / 'gaps.md'} and gaps.json")
        return 0

    if args.cmd == "inspect":
        print(embed.RetailRecognition(provider=args.provider).describe())
        return 0

    docs = zip_json(args.zip.read_bytes())
    for d in docs:
        text = json.dumps(d, indent=2)
        print(text[:3000] + ("\n..." if len(text) > 3000 else ""))
    boxes = [b for d in docs for b in parse_detections(d, args.width, args.height, args.box_format)]
    print(f"{len(docs)} JSON documents, {len(boxes)} boxes read: " + ", ".join(f"{k} {sum(b.label == k for b in boxes)}" for k in sorted({b.label for b in boxes})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
