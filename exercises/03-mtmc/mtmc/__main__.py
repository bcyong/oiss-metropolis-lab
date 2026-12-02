"""Command line for exercise 3. Run `uv run python -m mtmc --help`."""

from __future__ import annotations

import argparse
import json
import secrets
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from lab.detectors.models import PROVIDER_HELP, ProviderUnavailable, provider_arg

from .appearance import ColorHistogram, ReIDNet, describe, read_frames
from .fusion import Settings
from .pipeline import Options, run, write
from .smartspaces import load_scene

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "smartspaces" / "MTMC_Tracking_2024"
DEFAULT_START = "2026-11-17T09:00:00-08:00"
OUT = ROOT / "out" / "03-mtmc"  # everything this exercise writes
RECORD = "default"  # --mcap with no folder: record to <out>/mcap
FOLDERS = {"reid": "reidentificationnet", "color": "color-histogram", "none": "position-only"}


def resolve(scene: str) -> Path:
    p = Path(scene)
    if p.is_dir():
        return p
    found = sorted(DATA.glob(f"*/{scene}"))
    if not found:
        raise FileNotFoundError(f"{scene} not found under {DATA}. Fetch it with exercises/03-mtmc/fetch/smartspaces.py.")
    return found[0]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m mtmc", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("inspect", help="print ReIdentificationNet's input and output tensors")
    i.add_argument("--model", type=Path)

    s = sub.add_parser("scene", help="check a scene's calibration against its ground truth and show the cameras")
    s.add_argument("scene", help="a scene folder name, such as scene_041, or a path")
    s.add_argument("--cameras", type=int, nargs="*")
    s.add_argument("--preview", type=Path, help="write the first frame of every camera, side by side, to this PNG")

    r = sub.add_parser("run", help="track people across cameras and write ShopperPath records")
    r.add_argument("scene")
    r.add_argument("--cameras", type=int, nargs="*", help="camera ids (default: every camera fetched)")
    r.add_argument("--seconds", type=float, help="only the first N seconds of the scene")
    r.add_argument("--appearance", choices=["reid", "color", "none"], default="reid")
    r.add_argument("--provider", type=provider_arg, default="cpu", help=PROVIDER_HELP)
    r.add_argument("--model", type=Path, help="a ReIdentificationNet .onnx (default: models/reidentificationnet)")
    r.add_argument("--detections", type=Path, help="a detector's boxes as JSONL (default: oracle boxes from the ground truth)")
    r.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    r.add_argument("--gate", type=float, default=Settings.gate_m, help="meters two cameras may disagree on one person")
    r.add_argument("--appearance-weight", type=float, default=Settings.appearance_weight)
    r.add_argument("--out", type=Path, help="default out/03-mtmc/<appearance>: reidentificationnet, color-histogram or position-only")
    r.add_argument("--start", default=DEFAULT_START, help="lab-day time of the scene's first frame")
    r.add_argument("--mcap", nargs="?", const=RECORD, help="also record the cameras and the floor plan for Foxglove, with a layout beside it, to <out>/mcap or the folder given")
    r.add_argument("--salt", help="fixes the path ids, for repeatable output (default: random every run)")

    args = p.parse_args(argv)
    try:
        return _run(args)
    except (FileNotFoundError, ValueError, ProviderUnavailable) as e:
        print(f"error: {e}")
        return 2


def _run(args) -> int:
    if args.cmd == "inspect":
        print(describe(args.model))
        return 0

    scene = load_scene(resolve(args.scene), args.cameras)
    if args.cmd == "scene":
        print(f"{scene.split}/{scene.name}: {len(scene.cameras)} cameras, {scene.frames} frames ({scene.frames / scene.fps:.0f} s)")
        if scene.truth is not None:
            print(f"  ground truth: {len(np.unique(scene.truth[:, 1]))} people in these cameras, {len(scene.truth)} boxes")
        for note in scene.notes:
            print(f"  {note}")
        for c in scene.cameras:
            x, y, z = c.pose.position
            err = "" if c.residual_m is None else f", median foot-point error {c.residual_m:.2f} m"
            print(f"  {c.name}: at ({x:.1f}, {y:.1f}, {z:.1f}) m, yaw {c.pose.yaw:.0f}, pitch {c.pose.pitch:.0f}, "
                  f"hfov {c.pose.hfov:.0f}{err}")
            print(f"    calibration: {c.calibration_note}")
        if args.preview:
            tiles = []
            for c in scene.cameras:
                for _, frame in read_frames(c.video, {0}):
                    tile = cv2.resize(frame, (480, 270))
                    cv2.putText(tile, c.name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    tiles.append(tile)
            if tiles:
                cols = 4
                while len(tiles) % cols:
                    tiles.append(np.zeros_like(tiles[0]))
                grid = np.vstack([np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)])
                args.preview.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.preview), grid)
                print(f"wrote {args.preview}")
        return 0

    embedder = None
    if args.appearance == "reid":
        embedder = ReIDNet(args.model, args.provider)
    elif args.appearance == "color":
        embedder = ColorHistogram()
    settings = replace(Settings(), gate_m=args.gate, appearance_weight=args.appearance_weight, fps=scene.fps)
    opts = Options(
        start=datetime.fromisoformat(args.start),
        seconds=args.seconds,
        stride=args.stride,
        detections=args.detections,
        settings=settings,
        salt=args.salt or secrets.token_hex(16),
    )
    out = args.out or OUT / FOLDERS[args.appearance]
    result = run(scene, opts, embedder)
    files = write(result, opts, out)
    summary = result.summary()
    print(f"{summary['scene']}: {summary['people_tracked']} people, {summary['seen_by_two_or_more_cameras']} seen by two or more cameras")
    print(f"  tracklets per camera: {summary['tracklets_per_camera']}")
    if result.before is not None:
        print(f"  tracklets only: {result.before.line()}")
        print(f"  fused:          {result.after.line()}")
    mcap = out / "mcap" if args.mcap == RECORD else Path(args.mcap) if args.mcap else None
    if mcap is not None:
        from .recording import record, write_layout

        mcap.mkdir(parents=True, exist_ok=True)
        records = [json.loads(line) for line in (files["day"] / "shopper-paths.jsonl").read_text().splitlines() if line]
        path = record(result, records, opts.start, mcap / f"{scene.name}.mcap")
        layout = write_layout([c.oiss_id for c in scene.cameras], result.floor.width, result.floor.depth,
                              mcap / f"{scene.name}.layout.json")
        print(f"  recording: {path} (Foxglove layout: {layout.name})")
    print(f"output: {out} (OISS records in oiss/, scores and the floor plan in reports/, AI City files in aicity/"
          + (", recordings in mcap/)" if mcap == out / "mcap" else ")"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
