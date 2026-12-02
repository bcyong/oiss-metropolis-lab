"""Exercise 3 end to end: one SmartSpaces scene in, ShopperPath records and a score out.

  boxes per camera (oracle or a detector's JSONL)
    -> per-camera tracklets (Kalman + Hungarian on IoU)
    -> foot points onto the floor through each camera's homography
    -> ReIdentificationNet embeddings of a few crops per tracklet
    -> clustering across cameras on floor position and appearance
    -> one fused floor track per person
    -> HOTA against the scene's ground truth, before and after fusion
    -> ShopperPath records for store lab-smartspaces, plus a floor-plan picture
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import detections as det
from .appearance import Embedder, crop, normalize, plan_crops, read_frames
from .fusion import GlobalTrack, Piece, Settings, fuse, make_piece
from .hota import Score, hota
from .smartspaces import Scene
from .store import Floor, floor_for, store_day
from .tracker import Tracklet, track


@dataclass
class Options:
    start: datetime
    seconds: float | None = None
    stride: int = 1
    detections: Path | None = None  # JSONL from a detector; None means oracle boxes from the ground truth
    dropout: float = 0.05
    jitter: float = 0.03
    seed: int = 0
    crops_per_tracklet: int = 8
    eval_stride: int = 5
    settings: Settings = field(default_factory=Settings)
    salt: str | None = None


@dataclass
class Result:
    scene: Scene
    floor: Floor
    tracklets: list[Tracklet]
    pieces: list[Piece]
    tracks: list[GlobalTrack]
    model: dict[str, str]
    before: Score | None = None
    after: Score | None = None
    frame_range: tuple[int, int] = (0, 0)

    def summary(self) -> dict:
        per_camera = {}
        for t in self.tracklets:
            per_camera[t.camera] = per_camera.get(t.camera, 0) + 1
        out = {
            "scene": f"{self.scene.split}/{self.scene.name}",
            "cameras": [c.id for c in self.scene.cameras],
            "frames": list(self.frame_range),
            "tracklets_per_camera": per_camera,
            "people_tracked": len(self.tracks),
            "seen_by_two_or_more_cameras": sum(1 for t in self.tracks if len(t.cameras) > 1),
            "appearance": self.model,
            "calibration": {c.id: {"source": c.calibration_note, "median_floor_error_m": c.residual_m} for c in self.scene.cameras},
        }
        for name, s in (("hota_tracklets_only", self.before), ("hota_fused", self.after)):
            if s is not None:
                out[name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in s.__dict__.items()}
        return out


def _range(scene: Scene, opts: Options) -> tuple[int, int]:
    end = scene.frames if scene.truth is not None else 10**9
    if opts.seconds:
        end = min(end, int(opts.seconds * scene.fps))
    return 0, end


def tracklets_for(scene: Scene, opts: Options, frames: tuple[int, int]) -> list[Tracklet]:
    out = []
    for c in scene.cameras:
        if opts.detections:
            boxes = det.from_jsonl(opts.detections, c.id, frames=frames, stride=opts.stride)
        else:
            if scene.truth is None:
                raise ValueError("oracle boxes need ground_truth.txt; pass --detections with a detector's boxes")
            boxes = det.from_truth(scene.truth, c.id, opts.dropout, opts.jitter, opts.seed, frames, opts.stride)
        out += track(c.id, boxes, max_age=max(15, 3 * opts.stride), min_length=max(3, 10 // opts.stride))
    return out


def embeddings(scene: Scene, tracklets: list[Tracklet], embedder: Embedder, per_tracklet: int) -> list[np.ndarray | None]:
    """Mean embedding per tracklet from a few crops, decoding each camera's video once."""
    result: list[np.ndarray | None] = [None] * len(tracklets)
    for c in scene.cameras:
        idx = [i for i, t in enumerate(tracklets) if t.camera == c.id]
        if not idx:
            continue
        plan = plan_crops([tracklets[i] for i in idx], per_tracklet)
        crops: dict[int, list[np.ndarray]] = {}
        for frame, image in read_frames(c.video, set(plan.by_frame)):
            for local, box in plan.by_frame[frame]:
                piece = crop(image, box)
                if piece is not None:
                    crops.setdefault(local, []).append(piece)
        for local, images in crops.items():
            vectors = embedder.embed(images)
            if len(vectors):
                result[idx[local]] = normalize(vectors.mean(0))
    return result


def predictions(tracks: list[GlobalTrack]) -> np.ndarray:
    """frame, id, x, y rows (world meters) for the frames a camera saw each person."""
    rows = [np.column_stack([t.frames[t.seen_by > 0], np.full((t.seen_by > 0).sum(), t.id), t.xy[t.seen_by > 0]]) for t in tracks]
    return np.vstack(rows) if rows else np.zeros((0, 4))


def tracklet_predictions(pieces: list[Piece]) -> np.ndarray:
    """The same rows with every tracklet as its own person: what you'd have with no cross-camera step."""
    rows = [np.column_stack([p.frames, np.full(len(p.frames), n), p.xy]) for n, p in enumerate(pieces, 1) if len(p.frames)]
    return np.vstack(rows) if rows else np.zeros((0, 4))


def truth_rows(scene: Scene, frames: tuple[int, int]) -> np.ndarray:
    gt = scene.truth
    gt = gt[(gt[:, 2] >= frames[0]) & (gt[:, 2] < frames[1])]
    return gt[:, [2, 1, 7, 8]]


def run(scene: Scene, opts: Options, embedder: Embedder | None) -> Result:
    frames = _range(scene, opts)
    tracklets = tracklets_for(scene, opts, frames)
    vectors = embeddings(scene, tracklets, embedder, opts.crops_per_tracklet) if embedder else [None] * len(tracklets)
    pieces = []
    for t, v in zip(tracklets, vectors):
        _, boxes = t.arrays()
        pieces.append(make_piece(t, scene.camera(t.camera).to_floor(boxes), v))
    tracks = fuse(pieces, opts.settings)
    model = {"name": embedder.name, "version": embedder.version} if embedder else {"name": "floor-position-only", "version": "0.1.0"}
    result = Result(scene, floor_for(scene), tracklets, pieces, tracks, model, frame_range=frames)
    if scene.truth is not None:
        lo, hi = frames
        hi = min(hi, scene.frames)
        scored = np.arange(lo, hi, max(1, opts.eval_stride) * opts.stride)
        gt = truth_rows(scene, (lo, hi))
        result.before = hota(gt, tracklet_predictions(pieces), scored)
        result.after = hota(gt, predictions(tracks), scored)
    return result


def write(result: Result, opts: Options, out: Path) -> dict[str, Path]:
    """Write a run the way exercises 1 and 2 do: the store day under oiss/, the scores and the
    floor plan under reports/, and the AI City files under aicity/<scene>/."""
    from .render import floor_plan

    out = Path(out)
    name = result.scene.name
    files = {}
    day = store_day(result.scene, result.floor, result.tracks, opts.start, result.model, opts.salt)
    files["day"] = day.write(out / "oiss")
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    summary = result.summary()
    (reports / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    files["summary"] = reports / f"{name}.json"
    (reports / f"{name}.md").write_text(report_markdown(result, summary))
    files["report"] = reports / f"{name}.md"
    files["floor"] = floor_plan(result, reports / f"{name}-floor-plan.png")
    files["aicity"] = write_aicity(result, out / "aicity" / name)
    return files


def report_markdown(result: Result, summary: dict) -> str:
    lines = [
        f"# {summary['scene']}: multi-camera tracking",
        "",
        f"- **Cameras:** {summary['cameras']}",
        f"- **Frames:** {summary['frames']}",
        f"- **Appearance:** {summary['appearance']}",
        f"- **People tracked:** {summary['people_tracked']}, {summary['seen_by_two_or_more_cameras']} seen by two or more cameras",
        "",
    ]
    if result.before is not None and result.after is not None:
        lines += [
            "| | HOTA | DetA | AssA | LocA |",
            "|---|---|---|---|---|",
        ]
        for label, s in (("Tracklets only", result.before), ("Fused across cameras", result.after)):
            lines.append(f"| {label} | {100 * s.hota:.1f} | {100 * s.deta:.1f} | {100 * s.assa:.1f} | {100 * s.loca:.1f} |")
        lines.append("")
    else:
        lines += ["No ground truth for this scene, so no scores.", ""]
    lines += [f"![Floor plan]({summary['scene']}-floor-plan.png)", ""]
    return "\n".join(lines)


def write_aicity(result: Result, folder: Path) -> Path:
    """pred.txt and the scene-to-camera file in the format the dataset's own evaluator reads."""
    lines = []
    for t in result.tracks:
        for p in t.pieces:
            fr, boxes = p.tracklet.arrays()
            pos = {int(f): xy for f, xy in zip(t.frames, t.xy)}
            for f, b in zip(fr, boxes):
                if int(f) in pos:
                    x, y = pos[int(f)]
                    lines.append(f"{p.camera} {t.id} {int(f)} {int(b[0])} {int(b[1])} {int(b[2])} {int(b[3])} {x:.3f} {y:.3f}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pred.txt").write_text("\n".join(lines) + "\n")
    scene_map = [{"scene_name": result.scene.name, "camera_ids": [c.id for c in result.scene.cameras]}]
    (folder / "scene_2_camera_id.json").write_text(json.dumps(scene_map, indent=2) + "\n")
    if result.scene.truth is not None:  # the ground truth for the same cameras and frames
        lo, hi = result.frame_range
        gt = result.scene.truth
        gt = gt[(gt[:, 2] >= lo) & (gt[:, 2] < hi)]
        rows = [f"{int(r[0])} {int(r[1])} {int(r[2])} {int(r[3])} {int(r[4])} {int(r[5])} {int(r[6])} {r[7]:.3f} {r[8]:.3f}" for r in gt]
        (folder / "ground_truth.txt").write_text("\n".join(rows) + "\n")
    return folder / "pred.txt"
