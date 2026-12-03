"""Command line for exercise 5. See exercises/05-lp-verify/README.md."""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

from lab.detectors.models import PROVIDER_HELP, provider_arg

from . import intel, poselift, retailaction
from .vlm import MAX_FRAMES, MAX_IMAGES

ROOT = Path(__file__).resolve().parents[3]  # the repo: data/, models/ and out/ are shared
DATA = ROOT / "data"
OUT = ROOT / "out" / "05-lp-verify"  # everything this exercise writes
RECORD = "default"  # --mcap with no folder: record to <out>/mcap


def frames_arg(value: str) -> int:
    n = int(value)
    if not 1 <= n <= MAX_FRAMES:
        raise argparse.ArgumentTypeError(f"must be 1 to {MAX_FRAMES}: NVIDIA's endpoint takes {MAX_IMAGES} images, four frames to each")
    return n


def cmd_poselift(args: argparse.Namespace) -> int:
    root = Path(args.data)
    pairs = poselift.find_videos(root)
    if not pairs:
        print(f"No PoseLift .pkl files under {root}. Run exercises/05-lp-verify/fetch/poselift.py for how to get them.", file=sys.stderr)
        return 1
    rule = poselift.Rule(**{f.name: getattr(args, f.name) for f in fields(poselift.Rule) if getattr(args, f.name, None) is not None})
    videos = [poselift.load_video(p, l) for p, l in pairs]
    result, alerts = poselift.score(videos, rule)
    text = poselift.report(result, rule)
    print(text)
    out = Path(args.out) / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "poselift-report.md").write_text(text)
    (out / "poselift-alerts.tsv").write_text(
        "video\tperson\twrist\treach_frame\tconceal_frame\tend_frame\n"
        + "".join(f"{a.video}\t{a.person}\t{a.wrist}\t{a.reach_frame}\t{a.conceal_frame}\t{a.end_frame}\n" for a in alerts)
    )
    print(f"wrote {out / 'poselift-report.md'}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from .feed import write_feed, write_layout, write_mcap
    from .pipeline import intel_candidates, retailaction_candidates, run
    from .vlm import Checker

    rule = retailaction.SweepRule(args.min_takes, args.radius)
    candidates = []
    if args.source in ("all", "intel"):
        candidates += intel_candidates(Path(args.intel))[: args.limit or None]
    if args.source in ("all", "retailaction"):
        candidates += retailaction_candidates(Path(args.retailaction), rule, args.controls)[: args.limit or None]
    if not candidates:
        print("No clips found. Run the fetch scripts first (see exercises/05-lp-verify/README.md).", file=sys.stderr)
        return 1
    from lab.detectors.models import ProviderUnavailable

    from .faces import FaceDetector

    try:
        detector = FaceDetector(args.provider, Path(args.model) if args.model else None)
    except (FileNotFoundError, ProviderUnavailable) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    checker = Checker(OUT / "cache" / "vlm", args.vlm_model, args.vlm, base_url=args.vlm_url)
    out = Path(args.out) if args.out else OUT / checker.folder
    print(f"{len(candidates)} candidates; faces blurred with {detector.name}; verdicts from {checker.name} on {checker.server} ({args.vlm})")
    outcomes, folder = run(
        candidates, out=out, detector=detector, detector_model=detector.provenance,
        checker=checker, frames_per_clip=args.frames, blur_mode=args.blur,
    )
    reports = out / "reports"
    write_feed(outcomes, reports)
    mcap = out / "mcap" if args.mcap == RECORD else Path(args.mcap) if args.mcap else None
    if mcap is not None:
        path = write_mcap(outcomes, mcap / "lp-verify.mcap")
        layout = write_layout(mcap / "lp-verify.layout.json")
        print(f"recording: {path} (Foxglove layout: {layout.name})")
    print((reports / "report.md").read_text())
    print(f"OISS day: {folder}\nAlert feed: {reports / 'feed.html'}\nReview log: {reports / 'review-log.jsonl'}")
    print(f"output: {out} (OISS records and evidence clips in oiss/, the report, logs and feed in reports/"
          + (", the recording in mcap/)" if mcap == out / "mcap" else ")"))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from lab.detectors.models import SPECS, describe, find_onnx

    try:
        print(describe(SPECS["peoplenet"], find_onnx(SPECS["peoplenet"])))
    except FileNotFoundError as e:
        print(f"PeopleNet: {e}")
    pl = poselift.find_videos(Path(args.poselift))
    print(f"PoseLift: {len(pl)} videos, {sum(1 for _, l in pl if l)} with labels, under {args.poselift}")
    if pl:
        v = poselift.load_video(*pl[0])
        print(f"  {v.name}: {v.n_frames} frames, {len(v.tracks)} people")
    clips = intel.find_clips(Path(args.intel))
    print(f"Intel: {len(clips)} clips, all innocent controls")
    for c in clips[: args.show]:
        print(f"  {c.id}: {c.description[:110]}")
    samples = retailaction.find_samples(Path(args.retailaction))
    sweeps, singles = retailaction.candidates(samples, retailaction.SweepRule(), 0)
    print(f"RetailAction: {len(samples)} samples, {len(sweeps)} shelf sweeps by the default rule")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m lp_verify", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("poselift", help="score the reach-then-conceal pose rule on PoseLift")
    a.add_argument("--data", default=str(DATA / "poselift"))
    a.add_argument("--out", default=str(OUT / "poselift"), help="default out/05-lp-verify/poselift; the report goes in its reports/")
    for f in fields(poselift.Rule):
        a.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=type(f.default), default=None, help=f"default {f.default}")
    a.set_defaults(fn=cmd_poselift)

    v = sub.add_parser("verify", help="blur, ask the VLM and write OISS Incidents and Evidence")
    v.add_argument("--source", choices=["all", "intel", "retailaction"], default="all")
    v.add_argument("--intel", default=str(DATA / "intel-retail"))
    v.add_argument("--retailaction", default=str(DATA / "retailaction"))
    v.add_argument("--limit", type=int, default=0, help="at most this many candidates per source")
    v.add_argument("--controls", type=int, default=10, help="single-take RetailAction clips mixed in as false alarms")
    v.add_argument("--min-takes", type=int, default=3)
    v.add_argument("--radius", type=float, default=0.15)
    v.add_argument("--frames", type=frames_arg, default=MAX_FRAMES, help=f"frames sent to the VLM per clip, four to an image (at most {MAX_FRAMES})")
    v.add_argument("--blur", choices=["faces", "people"], default="faces")
    v.add_argument("--vlm", choices=["live", "replay", "off"], default="live")
    v.add_argument("--vlm-model", default=None, help="default: $NVIDIA_VISION_MODEL or Nemotron 3 Nano Omni")
    v.add_argument("--vlm-url", default=None, help="an OpenAI-compatible server's base URL, such as http://localhost:8080/v1 (default: $VLM_BASE_URL or build.nvidia.com)")
    v.add_argument("--model", default=None, help="PeopleNet .onnx (default: the first under models/peoplenet/)")
    v.add_argument("--provider", type=provider_arg, default="cpu", help=PROVIDER_HELP)
    v.add_argument("--mcap", nargs="?", const=RECORD, default=None, help="also record for Foxglove, with a layout beside it, to <out>/mcap or the folder given")
    v.add_argument("--out", default=None, help="default out/05-lp-verify/<vlm>: the VLM model's name, or no-vlm with --vlm off")
    v.set_defaults(fn=cmd_verify)

    i = sub.add_parser("inspect", help="what models and data were found")
    i.add_argument("--poselift", default=str(DATA / "poselift"))
    i.add_argument("--intel", default=str(DATA / "intel-retail"))
    i.add_argument("--retailaction", default=str(DATA / "retailaction"))
    i.add_argument("--show", type=int, default=10)
    i.set_defaults(fn=cmd_inspect)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
