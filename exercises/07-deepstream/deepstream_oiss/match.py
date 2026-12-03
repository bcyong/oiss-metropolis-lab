"""How closely DeepStream's boxes match exercise 1's: the same PeopleNet, run by ONNX
Runtime and decoded in NumPy, on the same frames.

Boxes are paired within each frame, best overlap first, and a pair counts when its
intersection over union is 0.5 or more, the usual bar for "the same detection". The
agreement is the F1 score of DeepStream's boxes against the reference: 100% means every box
on both sides found its partner. Differences come from TensorRT's precision (INT8 against
ONNX Runtime's float), nvinfer's resizing and its box clustering.

The floor counts are compared too: people on the floor per frame, after both sets of boxes
go through the same casting and cross-camera merge, which is what a ZoneMetric counts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lab.detectors.boxes import Detection, iou

IOU = 0.5


@dataclass
class Match:
    reference: int = 0
    deepstream: int = 0
    matched: int = 0
    ious: list[float] = field(default_factory=list)
    count_errors: list[int] = field(default_factory=list)  # people on the floor, DeepStream minus reference
    frames: int = 0

    def add(self, ds: list[Detection], ref: list[Detection]) -> None:
        self.reference += len(ref)
        self.deepstream += len(ds)
        pairs = []
        if ds and ref:
            boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in ref], float)
            for i, a in enumerate(ds):
                for j, v in enumerate(iou(np.array([a.x1, a.y1, a.x2, a.y2], float), boxes)):
                    pairs.append((float(v), i, j))
        pairs.sort(reverse=True)
        used_a, used_b = set(), set()
        for v, i, j in pairs:
            if v < IOU:
                break
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            self.matched += 1
            self.ious.append(v)

    @property
    def recall(self) -> float:
        return self.matched / self.reference if self.reference else 0.0

    @property
    def precision(self) -> float:
        return self.matched / self.deepstream if self.deepstream else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def summary(self) -> dict:
        return {
            "frames": self.frames,
            "referenceBoxes": self.reference,
            "deepstreamBoxes": self.deepstream,
            "matched": self.matched,
            "recall": round(self.recall, 3),
            "precision": round(self.precision, 3),
            "f1": round(self.f1, 3),
            "meanIoU": round(float(np.mean(self.ious)), 3) if self.ious else None,
            "floorCountMAE": round(float(np.mean(np.abs(self.count_errors))), 3) if self.count_errors else None,
            "floorCountBias": round(float(np.mean(self.count_errors)), 3) if self.count_errors else None,
        }


def save_reference(path: Path, frames: dict[str, dict[int, list[Detection]]], meta: dict) -> None:
    body = dict(meta)
    body["frames"] = {
        cam: {str(f): [[round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1), round(d.score, 3)] for d in dets]
              for f, dets in by_frame.items()}
        for cam, by_frame in frames.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body) + "\n")


def load_reference(path: Path) -> tuple[dict, dict[str, dict[int, list[Detection]]]]:
    body = json.loads(path.read_text())
    frames = {
        cam: {int(f): [Detection("person", s, x1, y1, x2, y2) for x1, y1, x2, y2, s in boxes] for f, boxes in by_frame.items()}
        for cam, by_frame in body.pop("frames").items()
    }
    return body, frames
