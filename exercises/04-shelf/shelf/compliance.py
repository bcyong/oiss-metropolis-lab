"""Read each facing of a shelf photo against the planogram.

For one look at a fixture:
  - units: detected products whose center falls in the facing
  - empty space: the share of the facing's width a detector's "empty shelf" boxes cover
  - fillLevel: units over capacity, capped by the space not seen empty, rounded to 5%
  - status: out_of_stock at or below 2.5%, low_stock below 25%, otherwise in_stock (the
    thresholds the OISS simulator's shelf readers use)
  - item: each unit crop goes to its nearest reference crop among the fixture's facings.
    When most units in a facing match another facing's item, clearly better than their
    own, the facing reads that item as observedGtin with the misplaced_item flag

Two looks at the same fixture agree when they give the same status and item. Only agreed
reads are sent, the way fixed shelf cameras hold a change until it repeats.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .boxes import EMPTY, PRODUCT, Box
from .embed import Embedder
from .planogram import Facing, Fixture

OUT_OF_STOCK = 0.025
LOW = 0.25


def status_of(fill: float) -> str:
    if fill <= OUT_OF_STOCK:
        return "out_of_stock"
    if fill < LOW:
        return "low_stock"
    return "in_stock"


@dataclass
class Read:
    facing: str
    status: str
    fill: float
    units: int
    confidence: float
    observed_gtin: str | None
    flags: list[str] = field(default_factory=list)
    unit_boxes: list[Box] = field(default_factory=list)
    match: dict = field(default_factory=dict)  # how the item was decided, for the report

    @property
    def key(self) -> tuple:
        return (self.status, self.observed_gtin, tuple(self.flags))


def _inside(b: Box, r: Box) -> bool:
    return r.x1 <= b.cx < r.x2 and r.y1 <= b.cy < r.y2


def _empty_share(region: Box, empties: list[Box]) -> float:
    spans = []
    for e in empties:
        oy = min(e.y2, region.y2) - max(e.y1, region.y1)
        if oy < 0.4 * region.h:
            continue
        a, b = max(e.x1, region.x1), min(e.x2, region.x2)
        if b > a:
            spans.append((a, b))
    covered, end = 0.0, region.x1
    for a, b in sorted(spans):
        a = max(a, end)
        if b > a:
            covered += b - a
            end = b
    return covered / region.w if region.w > 0 else 0.0


def crop(image: np.ndarray, b: Box) -> np.ndarray:
    x1, y1, x2, y2 = b.clip(image.shape[1], image.shape[0]).ints()
    return image[y1 : max(y2, y1 + 1), x1 : max(x2, x1 + 1)]


@dataclass
class References:
    """Reference embeddings for a fixture's items, taken from the planogram photo."""

    facings: list[str]
    gtins: list[str]
    vectors: np.ndarray

    @classmethod
    def build(cls, fixture: Fixture, planogram_image: np.ndarray, embedder: Embedder) -> "References":
        with_ref = [f for f in fixture.facings if f.reference is not None]
        crops = [crop(planogram_image, f.reference) for f in with_ref]
        vecs = embedder.embed(crops) if crops else np.zeros((0, 1), np.float32)
        return cls([f.id for f in with_ref], [f.gtin for f in with_ref], vecs)


def read_fixture(
    fixture: Fixture,
    image: np.ndarray,
    detections: list[Box],
    refs: References,
    embedder: Embedder,
    min_score: float = 0.3,
    margin: float = 0.05,
) -> list[Read]:
    products = [b for b in detections if b.label == PRODUCT and b.score >= min_score]
    empties = [b for b in detections if b.label == EMPTY and b.score >= min_score]
    reads = []
    for f in fixture.facings:
        units = [p for p in products if _inside(p, f.region)]
        fill = min(1.0, len(units) / f.capacity, 1.0 - _empty_share(f.region, empties))
        fill = round(fill * 20) / 20
        status = status_of(fill)
        scores = [u.score for u in units]
        confidence = round(float(np.mean(scores)) if scores else 0.8, 2)
        observed, flags, how = _item(f, image, units, refs, embedder, margin)
        reads.append(Read(f.id, status, fill, len(units), min(confidence, 0.99), observed, flags, units, how))
    return reads


def _item(f: Facing, image: np.ndarray, units: list[Box], refs: References, embedder: Embedder, margin: float):
    if not units or not len(refs.facings):
        return None, [], {}
    vecs = embedder.embed([crop(image, u) for u in units])
    sims = vecs @ refs.vectors.T  # units x references
    best = sims.argmax(axis=1)
    own = refs.facings.index(f.id) if f.id in refs.facings else None
    votes: dict[int, int] = {}
    for i, j in enumerate(best):
        if own is None or j == own or sims[i, j] - sims[i, own] > margin:
            votes[int(j)] = votes.get(int(j), 0) + 1
    if not votes:
        return f.gtin, [], {"votes": 0}
    winner, count = max(votes.items(), key=lambda kv: kv[1])
    how = {"best": refs.facings[winner], "votes": count, "of": len(units)}
    if own is not None and winner != own and count > len(units) / 2:
        return refs.gtins[winner], ["misplaced_item"], how
    if own is None:
        # No reference for this facing (it was empty on the planogram photo): only name an
        # item when the match is strong.
        top = float(sims[:, winner].mean())
        return (refs.gtins[winner], ["misplaced_item"], how) if top > 0.9 and count > len(units) / 2 else (None, [], how)
    return f.gtin, [], how


def agree(first: list[Read], second: list[Read]) -> tuple[list[Read], list[str]]:
    """Reads that hold across both looks, and the facings held back because they didn't."""
    by_id = {r.facing: r for r in first}
    kept, held = [], []
    for r in second:
        a = by_id.get(r.facing)
        if a is not None and a.key == r.key:
            r.confidence = min(r.confidence, a.confidence)
            kept.append(r)
        else:
            held.append(r.facing)
    return kept, held
