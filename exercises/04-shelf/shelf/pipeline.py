"""Exercise 4 end to end: shelf photos in, a lab-shelves store day of OISS records out.

For each photo (one gondola section):
  1. the planogram comes from the dataset's own boxes (planogram.py)
  2. the shelf camera takes two looks five minutes apart: the photo, and the same photo a
     little brighter and re-encoded (or, with --swap, a copy with two items swapped)
  3. the detector finds products, and empty shelf where it can, on each look
  4. each facing is read against the planogram: fill level, status, and which item is there
  5. reads that hold for both looks become ShelfObservation records, with Evidence for every
     low, empty or flagged one
The dataset's boxes, read the same way, are the reference each detector's reads are scored
against.

Output under out (out/04-shelf/<detector>/ by default), the same layout as exercises 1-3:
  oiss/                     the OISS output: index.json, and lab-shelves/<date>/ with the
                            store day (store-layout.json, shelf-observations.jsonl,
                            evidence.jsonl, manifest.json) and the crops the Evidence
                            records point to under lab-shelves/evidence/
  reports/                  the compliance report, an annotated image per photo and the
                            planogram with pixel regions (planogram.json)
  mcap/                     with --mcap: shelves.mcap and shelves.layout.json for Foxglove
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence

import cv2

from lab.oiss import Day
from . import planogram as pg
from .annotate import draw
from .boxes import EMPTY, PRODUCT, score
from .compliance import Read, References, agree, read_fixture
from .dataset import ShelfPhoto
from .detectors import Detector, Labels
from .edits import second_look, swap
from .embed import Embedder
from .records import observations

LOOK_GAP = timedelta(minutes=5)
RECORDING = "shelves.mcap"  # in the --mcap folder
LAYOUT = "shelves.layout.json"  # the Foxglove layout beside it


@dataclass
class FixtureResult:
    fixture: str
    photo: str
    reads: list[Read]
    held: list[str]
    truth: list[Read]
    detection: dict
    empties: int
    swapped: tuple[str, str] | None = None


@dataclass
class RunResult:
    detector: str
    embedder: str
    day: Path
    report: Path
    fixtures: list[FixtureResult] = field(default_factory=list)
    observations: int = 0
    evidence: int = 0


def run(
    photos: Sequence[ShelfPhoto],
    detector: Detector,
    embedder: Embedder,
    out: Path | str,
    start: datetime,
    swap_pair: tuple[str, str] | None = None,
    mcap: Path | None = None,
    min_score: float = 0.3,
) -> RunResult:
    """mcap is a folder: with one, the looks go to <mcap>/shelves.mcap with a Foxglove
    layout beside it."""
    out = Path(out)
    oiss = out / "oiss"
    plan = pg.build(photos)
    if swap_pair and not any({swap_pair[0], swap_pair[1]} <= {f.id for f in fx.facings} for fx in plan.fixtures):
        raise ValueError(f"--swap needs two facings on the same section; {' and '.join(swap_pair)} aren't")
    store_folder = oiss / pg.STORE
    day = Day(pg.store_layout(plan, start - timedelta(hours=1)), f"{start:%Y-%m-%d}")
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    pg.write(plan, reports / "planogram.json")
    model = {"name": f"{detector.name}+{embedder.name}", "version": f"{detector.version}+{embedder.version}"}
    recorder = None
    if mcap:
        from .recording import Recorder, write_layout

        mcap = Path(mcap)
        recorder = Recorder(mcap / RECORDING)
        write_layout([fx.camera for fx in plan.fixtures], mcap / LAYOUT)
    labels = Labels()
    result = RunResult(detector.name, embedder.name, store_folder / f"{start:%Y-%m-%d}", reports / "compliance.md")
    t1, t2 = start, start + LOOK_GAP
    try:
        for photo, fx in zip(photos, plan.fixtures):
            original = photo.image()
            refs = References.build(fx, original, embedder)
            shelf = original
            swapped = None
            if swap_pair and {swap_pair[0], swap_pair[1]} <= {f.id for f in fx.facings}:
                shelf = swap(original, photo, plan.facing(swap_pair[0]), plan.facing(swap_pair[1]))
                swapped = swap_pair
                cv2.imwrite(str(reports / f"{photo.name}-swapped.jpg"), shelf)
            looks = [shelf, second_look(shelf)]
            found = [detector.detect(img, photo) for img in looks]
            reads = [read_fixture(fx, img, d, refs, embedder, min_score) for img, d in zip(looks, found)]
            kept, held = agree(*reads)
            truth = read_fixture(fx, looks[0], labels.detect(looks[0], photo), refs, embedder, min_score)

            obs, ev = observations(fx, kept, looks[1], (t1, t2), model, store_folder)
            for r in ev + obs:
                day.add(r)
            result.observations += len(obs)
            result.evidence += len(ev)

            products = [b for b in found[0] if b.label == PRODUCT and b.score >= min_score]
            result.fixtures.append(
                FixtureResult(
                    fx.id, photo.name, kept, held, truth,
                    score([(products, photo.products)]),
                    sum(1 for b in found[0] if b.label == EMPTY and b.score >= min_score),
                    swapped,
                )
            )
            cv2.imwrite(str(reports / f"{photo.name}.jpg"), draw(looks[1], fx, kept, held))
            if recorder:
                recorder.look(fx, t1, looks[0], products, reads[0])
                recorder.look(fx, t2, looks[1], [b for b in found[1] if b.label == PRODUCT], kept)
                for r in obs:
                    recorder.record(t2, r)
    finally:
        if recorder:
            recorder.close()
    day.write(oiss)
    result.report.write_text(report(result, plan))
    return result


def _label(r: Read) -> str:
    return "misplaced" if "misplaced_item" in r.flags else r.status


def summary(result: RunResult) -> dict:
    counts = Counter(_label(r) for fr in result.fixtures for r in fr.reads)
    held = sum(len(fr.held) for fr in result.fixtures)
    agree_n = total = 0
    for fr in result.fixtures:
        truth = {r.facing: r for r in fr.truth}
        for r in fr.reads:
            total += 1
            agree_n += truth[r.facing].status == r.status
    tp = sum(fr.detection["tp"] for fr in result.fixtures)
    fp = sum(fr.detection["fp"] for fr in result.fixtures)
    fn = sum(fr.detection["fn"] for fr in result.fixtures)
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    det = {"precision": round(p, 3), "recall": round(r_, 3), "f1": round(2 * p * r_ / (p + r_), 3) if p + r_ else 0.0}
    return {
        "facings": sum(len(fr.reads) + len(fr.held) for fr in result.fixtures),
        "sent": sum(len(fr.reads) for fr in result.fixtures),
        "held": held,
        "counts": dict(counts),
        "statusAgreement": round(agree_n / total, 3) if total else None,
        "detection": det,
    }


def report(result: RunResult, plan: pg.Planogram) -> str:
    s = summary(result)
    c = s["counts"]
    lines = [
        f"# Shelf compliance: {result.detector}",
        "",
        f"Store {pg.STORE}, planogram {plan.version}, {len(result.fixtures)} gondola sections, "
        f"item matching by {result.embedder}.",
        "",
        "| Facings | Sent | Held (looks disagreed) | In stock | Low stock | Out of stock | Misplaced |",
        "|---|---|---|---|---|---|---|",
        f"| {s['facings']} | {s['sent']} | {s['held']} | {c.get('in_stock', 0)} | {c.get('low_stock', 0)} | "
        f"{c.get('out_of_stock', 0)} | {c.get('misplaced', 0)} |",
        "",
        f"Product detection against the dataset's boxes (IoU 0.5): precision {s['detection']['precision']}, "
        f"recall {s['detection']['recall']}, F1 {s['detection']['f1']}.",
        "",
        f"Status agreement with the same reads made from the dataset's boxes: {s['statusAgreement']}.",
        "",
        "| Section | Photo | Facings | Sent | Low | Out | Misplaced | Empty-shelf boxes | Detection F1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fr in result.fixtures:
        k = Counter(_label(r) for r in fr.reads)
        lines.append(
            f"| {fr.fixture} | {fr.photo} | {len(fr.reads) + len(fr.held)} | {len(fr.reads)} | {k.get('low_stock', 0)} | "
            f"{k.get('out_of_stock', 0)} | {k.get('misplaced', 0)} | {fr.empties} | {fr.detection['f1']} |"
        )
    flagged = [(fr, r) for fr in result.fixtures for r in fr.reads if r.status != "in_stock" or r.flags]
    if flagged:
        lines += ["", "## Exceptions", "", "| Facing | Status | Fill | Units | Flag | Item seen |", "|---|---|---|---|---|---|"]
        for fr, r in flagged:
            item = r.observed_gtin or ""
            planned = plan.facing(r.facing).gtin
            seen = "" if not item else ("planogram item" if item == planned else item)
            lines.append(f"| {r.facing} | {r.status} | {int(r.fill * 100)}% | {r.units} | {', '.join(r.flags)} | {seen} |")
    for fr in result.fixtures:
        if fr.swapped:
            hit = [f for f in fr.swapped if any(r.facing == f and r.flags for r in fr.reads)]
            lines += ["", f"Swap test on {fr.photo}: {len(hit)} of 2 swapped facings flagged misplaced_item ({', '.join(fr.swapped)})."]
    return "\n".join(lines) + "\n"
