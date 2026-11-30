"""Per-camera person boxes for the tracker, from either of two sources.

- truth: the scene's ground-truth boxes with every identity removed, a few dropped and the
  rest jittered, so the exercise isolates the multi-camera problem. Call it an oracle
  detector: it never misses a person by being bad at people, only by chance.
- a JSONL file from any detector, one box per line:
      {"camera": 264, "frame": 0, "box": [x, y, width, height], "score": 0.91}
  PeopleNet from exercise 1, run on SmartSpaces video, can write this.

Each source returns {frame: array of rows [x, y, w, h, score]} for one camera.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

Boxes = dict[int, np.ndarray]


def from_truth(truth: np.ndarray, camera: int, dropout: float = 0.05, jitter: float = 0.03, seed: int = 0,
               frames: tuple[int, int] | None = None, stride: int = 1) -> Boxes:
    rows = truth[truth[:, 0] == camera]
    if frames is not None:
        rows = rows[(rows[:, 2] >= frames[0]) & (rows[:, 2] < frames[1])]
    if stride > 1:
        rows = rows[rows[:, 2] % stride == 0]
    rng = np.random.default_rng([seed, camera])
    keep = rng.random(len(rows)) >= dropout
    rows = rows[keep]
    boxes = rows[:, 3:7].copy()
    if jitter > 0:
        scale = boxes[:, [2, 3, 2, 3]] * jitter
        boxes += rng.normal(0, 1, boxes.shape) * scale
        boxes[:, 2:] = np.maximum(boxes[:, 2:], 2.0)
    out: dict[int, list] = defaultdict(list)
    for f, b in zip(rows[:, 2].astype(int), boxes):
        out[int(f)].append([*b, 1.0])
    return {f: np.asarray(v, dtype=float) for f, v in sorted(out.items())}


def _camera_id(value) -> int:
    if isinstance(value, str):
        return int(value.rsplit("_", 1)[-1].rsplit("-", 1)[-1])
    return int(value)


def from_jsonl(path: Path, camera: int, min_score: float = 0.3,
               frames: tuple[int, int] | None = None, stride: int = 1) -> Boxes:
    out: dict[int, list] = defaultdict(list)
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if _camera_id(d["camera"]) != camera or d.get("score", 1.0) < min_score:
                continue
            frame = int(d["frame"])
            if frames is not None and not frames[0] <= frame < frames[1]:
                continue
            if frame % stride:
                continue
            out[frame].append([*map(float, d["box"]), float(d.get("score", 1.0))])
    return {f: np.asarray(v, dtype=float) for f, v in sorted(out.items())}
