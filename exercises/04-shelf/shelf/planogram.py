"""Build store lab-shelves' planogram from the dataset's own boxes.

Each photo is one gondola section (a fixture). Its price tags give the shelves and the
facings, the way a merchandiser reads a shelf: tags in the same row sit on one shelf,
counted from the bottom, and each tag marks one facing, the slot one item holds. The
product boxes above a tag are that facing's units.

  - shelves: price tags clustered into rows by height; level 0 is the bottom row
  - facings: one per tag, from its left edge to the next tag's (shelf-edge labels sit at
    the left of the item they price), and from the shelf above down to the tag. The first
    facing reaches back to the shelf's first product and the last one as far as its
    products go, or a typical facing's width when it's empty
  - capacity: the units that fit across the facing, the larger of the product boxes in it
    and its width over the shelf's median product width, so a facing that was already
    short on the day of the photo still gets a full capacity
  - item: a made-up GS1 02 item number per facing (the photos don't say which products they
    show), and the facing's leftmost product crop as its reference image

The planogram is a planogram.json of pixel regions for this lab, plus the StoreLayout record
that OISS carries: fixtures, shelves and facings with item, facings and capacity.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np

from lab.oiss import make_record
from .boxes import Box, median_width
from .dataset import ShelfPhoto

STORE = "lab-shelves"
SECTION_M = 1.2  # a standard 4 ft gondola section; the photos carry no scale
AISLE = "aisle-1"


def gs1_02(photo: int, facing: int) -> str:
    """A 14-digit GS1 restricted-circulation number (prefix 02) with a valid check digit."""
    body = f"02{photo:04d}{facing:07d}"
    total = sum(int(d) * (3 if i % 2 == 0 else 1) for i, d in enumerate(reversed(body)))
    return body + str((10 - total % 10) % 10)


@dataclass
class Facing:
    id: str
    fixture: str
    shelf: str
    level: int
    sequence: int
    region: Box  # pixels on the photo
    tag: Box
    gtin: str
    capacity: int
    units: int  # product boxes in the region on the photo
    reference: Box | None  # the crop used as the item's reference image


@dataclass
class Fixture:
    id: str
    photo: str
    camera: str
    width: int
    height: int
    facings: list[Facing] = field(default_factory=list)

    @property
    def levels(self) -> int:
        return 1 + max((f.level for f in self.facings), default=-1)


@dataclass
class Planogram:
    version: str
    fixtures: list[Fixture]

    def facing(self, facing_id: str) -> Facing:
        for fx in self.fixtures:
            for f in fx.facings:
                if f.id == facing_id:
                    return f
        raise KeyError(facing_id)

    def fixture_for(self, photo: str) -> Fixture:
        for fx in self.fixtures:
            if fx.photo == photo:
                return fx
        raise KeyError(photo)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


def tag_rows(tags: Sequence[Box], image_height: int) -> list[list[Box]]:
    """Price tags grouped into shelf rows, bottom row first, each row left to right."""
    if not tags:
        return []
    gap = max(float(np.median([t.h for t in tags])), image_height * 0.03)
    rows: list[list[Box]] = []
    for t in sorted(tags, key=lambda t: t.cy):
        if rows and t.cy - np.mean([r.cy for r in rows[-1]]) <= gap:
            rows[-1].append(t)
        else:
            rows.append([t])
    rows = [sorted(r, key=lambda t: t.x1) for r in rows]
    return list(reversed(rows))


def _inside(b: Box, region: Box) -> bool:
    return region.x1 <= b.cx < region.x2 and region.y1 <= b.cy < region.y2


def build_fixture(photo: ShelfPhoto, index: int, min_tag_gap: float = 0.0) -> Fixture:
    fx_id = f"sec-{index:02d}"
    fixture = Fixture(fx_id, photo.name, f"shelf-cam-{index:02d}", photo.width, photo.height)
    rows = tag_rows(photo.prices, photo.height)
    # Tags closer than half a typical product (or min_tag_gap px) are two labels for one
    # item, or one label boxed twice: keep the first, so no facing comes out narrower
    # than an item.
    merge = max(min_tag_gap, 0.5 * (median_width(photo.products) or 0.0))
    n = 0
    for level, row in enumerate(rows):
        tags: list[Box] = []
        for t in row:
            if tags and t.x1 - tags[-1].x1 < merge:
                continue
            tags.append(t)
        top_of_tags = min(t.y1 for t in tags)
        above = rows[level + 1] if level + 1 < len(rows) else None
        ceiling = max(t.y2 for t in above) if above else 0.0
        in_row = [p for p in photo.products if ceiling <= p.cy < top_of_tags]
        unit = median_width(in_row) or median_width(photo.products) or photo.width / 10
        shelf_id = f"{fx_id}-s{level}"
        steps = [b.x1 - a.x1 for a, b in zip(tags, tags[1:])]
        typical = float(np.median(steps)) if steps else photo.width - tags[0].x1
        for seq, tag in enumerate(tags):
            # The ends of a shelf: as far as its products go, and a last facing at least as
            # wide as a typical one, so an empty facing at the end still has its width.
            left = min([tag.x1] + [p.x1 for p in in_row if p.cx < tag.x1]) if seq == 0 else tag.x1
            if seq == len(tags) - 1:
                ends = [p.x2 for p in in_row if p.cx >= tag.x1]
                right = min(float(photo.width), max([tag.x2, tag.x1 + typical] + ends))
            else:
                right = tags[seq + 1].x1
            region = Box(left, ceiling, right, top_of_tags, "facing")
            units = sorted((p for p in in_row if _inside(p, region)), key=lambda p: p.x1)
            n += 1
            fixture.facings.append(
                Facing(
                    id=f"{shelf_id}-f{seq:02d}",
                    fixture=fx_id,
                    shelf=shelf_id,
                    level=level,
                    sequence=seq,
                    region=region,
                    tag=tag,
                    gtin=gs1_02(index, n),
                    capacity=max(len(units), int(round(region.w / unit)), 1),
                    units=len(units),
                    reference=units[0] if units else None,
                )
            )
    return fixture


def build(photos: Sequence[ShelfPhoto], version: str = "lab-shelves-1") -> Planogram:
    return Planogram(version, [build_fixture(p, i + 1) for i, p in enumerate(photos)])


def store_layout(plan: Planogram, time: datetime) -> dict:
    """The StoreLayout record: one aisle, a gondola section per photo, a shelf camera facing each."""
    n = len(plan.fixtures)
    width, depth = 2 + 1.4 * n, 6.0
    fixtures, shelves, facings, cameras = [], [], [], []
    for i, fx in enumerate(plan.fixtures):
        x0 = 1 + 1.4 * i
        fixtures.append(
            {
                "id": fx.id,
                "zone": AISLE,
                "kind": "gondola",
                "footprint": [{"x": x0, "y": 2.0}, {"x": x0 + SECTION_M, "y": 2.0}, {"x": x0 + SECTION_M, "y": 2.6}, {"x": x0, "y": 2.6}],
            }
        )
        for level in range(fx.levels):
            shelves.append({"id": f"{fx.id}-s{level}", "fixture": fx.id, "level": level})
        for f in fx.facings:
            facings.append(
                {
                    "id": f.id,
                    "shelf": f.shelf,
                    "sequence": f.sequence,
                    "width": max(round(f.region.w / fx.width * SECTION_M, 3), 0.001),
                    "gtin": f.gtin,
                    "facings": max(f.units, 1),
                    "capacity": f.capacity,
                }
            )
        cameras.append(
            {
                "id": fx.camera,
                "position": {"x": round(x0 + SECTION_M / 2, 3), "y": 4.6, "z": 2.4},
                "yaw": -90,
                "pitch": -15,
                "hfov": 70,
                "vfov": 50,
                "range": 4,
                "covers": [AISLE],
            }
        )
    return make_record(
        "StoreLayout",
        store=STORE,
        device="layout",
        id=f"map-{STORE}-{time:%Y-%m-%d}",
        subject=STORE,
        time=time,
        source_kind="space_planning",
        data={
            "store": {
                "id": STORE,
                "name": "Lab shelves (Supermarket Shelves photos)",
                "timezone": "America/Los_Angeles",
                "floor": {"width": round(width, 3), "depth": depth, "units": "m"},
            },
            "planogramVersion": plan.version,
            "zones": [
                {
                    "id": AISLE,
                    "name": "Aisle 1",
                    "kind": "aisle",
                    "polygon": [{"x": 0.5, "y": 1.5}, {"x": width - 0.5, "y": 1.5}, {"x": width - 0.5, "y": 5.5}, {"x": 0.5, "y": 5.5}],
                }
            ],
            "fixtures": fixtures,
            "shelves": shelves,
            "facings": facings,
            "cameras": cameras,
        },
    )


def write(plan: Planogram, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.to_json())
    return path
