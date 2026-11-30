"""Gap detection at scale on SKU-110K's test split.

SKU-110K has product boxes and nothing else, so there is no planogram to check. What it can
show is how often a detector's boxes reveal a gap on the shelf, next to how often the
dataset's own boxes do: the same gap finder runs on both, and the dataset's gaps are the
reference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from . import gaps
from .boxes import EMPTY, PRODUCT, score
from .dataset import ShelfPhoto
from .detectors import Detector


def run(photos: Sequence[ShelfPhoto], detector: Detector, out: Path, factor: float = 1.0, min_score: float = 0.3) -> dict:
    pairs = []
    with_gap_truth = with_gap_found = with_empty_box = 0
    tp = fp = fn = 0
    per_image = []
    for photo in photos:
        found = detector.detect(photo.image(), photo)
        products = [b for b in found if b.label == PRODUCT and b.score >= min_score]
        empties = [b for b in found if b.label == EMPTY and b.score >= min_score]
        pairs.append((products, photo.products))
        g_truth = gaps.find(photo.products, factor)
        g_found = gaps.find(products, factor)
        a, b, c = gaps.compare(g_found, g_truth)
        tp, fp, fn = tp + a, fp + b, fn + c
        with_gap_truth += bool(g_truth)
        with_gap_found += bool(g_found)
        with_empty_box += bool(empties)
        per_image.append({"image": photo.path.name, "gapsTruth": len(g_truth), "gapsFound": len(g_found), "emptyBoxes": len(empties), "products": len(products)})
    n = len(photos) or 1
    result = {
        "detector": detector.name,
        "images": len(photos),
        "gapFactor": factor,
        "imagesWithGap": {"dataset": with_gap_truth, "detector": with_gap_found, "detectorEmptyBoxes": with_empty_box},
        "gapRate": {"dataset": round(with_gap_truth / n, 3), "detector": round(with_gap_found / n, 3)},
        "gapMatch": {"tp": tp, "fp": fp, "fn": fn, "recall": round(tp / (tp + fn), 3) if tp + fn else None, "precision": round(tp / (tp + fp), 3) if tp + fp else None},
        "detection": score(pairs),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"gaps-{detector.name}.json").write_text(json.dumps({**result, "perImage": per_image}, indent=2) + "\n")
    (out / f"gaps-{detector.name}.md").write_text(markdown(result))
    return result


def markdown(r: dict) -> str:
    g, d, m = r["imagesWithGap"], r["detection"], r["gapMatch"]
    return "\n".join(
        [
            f"# Gap detection on SKU-110K: {r['detector']}",
            "",
            f"{r['images']} test images. A gap is shelf space wider than {r['gapFactor']}x the row's median product width.",
            "",
            "| | Images with a gap | Share |",
            "|---|---|---|",
            f"| Dataset boxes | {g['dataset']} | {r['gapRate']['dataset']} |",
            f"| {r['detector']} boxes | {g['detector']} | {r['gapRate']['detector']} |",
            f"| {r['detector']} empty-shelf boxes | {g['detectorEmptyBoxes']} | |",
            "",
            f"Gaps matched to the dataset's (IoU 0.3): recall {m['recall']}, precision {m['precision']}.",
            "",
            f"Product detection (IoU 0.5): precision {d['precision']}, recall {d['recall']}, F1 {d['f1']}.",
            "",
        ]
    )
