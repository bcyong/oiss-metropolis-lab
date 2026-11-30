"""Command line for exercise 5. See exercises/05-lp-verify/README.md."""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

from . import intel, poselift, retailaction
from .peoplenet import MODEL_DIR, PeopleNet, find_model

ROOT = Path(__file__).resolve().parents[3]  # the repo: data/, models/ and out/ are shared
DATA = ROOT / "data"
OUT = ROOT / "out" / "lp-verify"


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
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "poselift-report.md").write_text(text)
    (out / "poselift-alerts.tsv").write_text(
        "video\tperson\twrist\treach_frame\tconceal_frame\tend_frame\n"
        + "".join(f"{a.video}\t{a.person}\t{a.wrist}\t{a.reach_frame}\t{a.conceal_frame}\t{a.end_frame}\n" for a in alerts)
    )
    print(f"wrote {out / 'poselift-report.md'}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from .feed import write_feed, write_mcap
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
    detector = PeopleNet(Path(args.model) if args.model else None, args.provider)
    out = Path(args.out)
    checker = Checker(out / "vlm-cache", args.vlm_model, args.vlm)
    print(f"{len(candidates)} candidates; faces blurred with {detector.name}; verdicts from {checker.name} ({args.vlm})")
    outcomes, folder = run(
        candidates, out=out, detector=detector, detector_model={"name": detector.name, "version": detector.version},
        checker=checker, frames_per_clip=args.frames, blur_mode=args.blur,
    )
    write_feed(outcomes, out)
    if args.mcap:
        write_mcap(outcomes, Path(args.mcap))
    print((out / "report.md").read_text())
    print(f"OISS day: {folder}\nAlert feed: {out / 'feed.html'}\nReview log: {out / 'review-log.jsonl'}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    model = find_model()
    print(f"PeopleNet: {model or f'not found under {MODEL_DIR}'}")
    if model:
        import onnxruntime as ort

        s = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        for t in s.get_inputs():
            print(f"  input  {t.name} {t.shape}")
        for t in s.get_outputs():
            print(f"  output {t.name} {t.shape}")
        print(f"  providers on this machine: {', '.join(ort.get_available_providers())}")
    pl = poselift.find_videos(Path(args.poselift))
    print(f"PoseLift: {len(pl)} videos, {sum(1 for _, l in pl if l)} with labels, under {args.poselift}")
    if pl:
        v = poselift.load_video(*pl[0])
        print(f"  {v.name}: {v.n_frames} frames, {len(v.tracks)} people")
    clips = intel.find_clips(Path(args.intel))
    print(f"Intel: {len(clips)} clips, {sum(c.concealment for c in clips)} read as concealment")
    for c in clips[: args.show]:
        print(f"  {'CONCEAL' if c.concealment else 'normal '} {c.id}: {c.description[:110]}")
    samples = retailaction.find_samples(Path(args.retailaction))
    sweeps, singles = retailaction.candidates(samples, retailaction.SweepRule(), 0)
    print(f"RetailAction: {len(samples)} samples, {len(sweeps)} shelf sweeps by the default rule")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m lp_verify", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("poselift", help="score the reach-then-conceal pose rule on PoseLift")
    a.add_argument("--data", default=str(DATA / "poselift"))
    a.add_argument("--out", default=str(OUT))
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
    v.add_argument("--frames", type=int, default=8, help="frames sent to the VLM per clip")
    v.add_argument("--blur", choices=["faces", "people"], default="faces")
    v.add_argument("--vlm", choices=["live", "replay", "off"], default="live")
    v.add_argument("--vlm-model", default=None, help="default: $NVIDIA_VISION_MODEL or Nemotron 3 Nano Omni")
    v.add_argument("--model", default=None, help="PeopleNet .onnx (default: the first under models/peoplenet/)")
    v.add_argument("--provider", choices=["cpu", "coreml"], default="cpu")
    v.add_argument("--mcap", default=None, help="also write an MCAP for Foxglove here")
    v.add_argument("--out", default=str(OUT))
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
