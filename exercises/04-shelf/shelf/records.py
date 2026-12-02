"""Turn agreed facing reads into OISS ShelfObservation and Evidence records.

Each ShelfObservation reports one facing: status and fillLevel, the planogram's item, the
item seen, and any flag. Behind every low, empty or flagged read sits an Evidence record
for a crop of the facing: cropped to the shelf (no shopper can be in it), with its sha256,
kept 30 days, and viewable by the store and department managers, as the OISS simulator's
shelf cameras do. The crop itself is written beside the day, at the record's uri.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from lab.oiss import make_record
from .boxes import Box
from .compliance import Read, crop
from .planogram import STORE, Fixture

EVIDENCE_DAYS = 30
EVIDENCE_ROLES = ["store_manager", "department_manager"]
# Fixed shelf cameras: OISS 0.3 tells sources apart by provenance.sourceKind.
SOURCE_KIND = "shelf_camera"


def _pad(b: Box, image: np.ndarray, frac: float = 0.08) -> Box:
    dx, dy = b.w * frac, b.h * frac
    return Box(b.x1 - dx, b.y1 - dy, b.x2 + dx, b.y2 + dy).clip(image.shape[1], image.shape[0])


def observations(
    fixture: Fixture,
    reads: list[Read],
    image: np.ndarray,
    window: tuple[datetime, datetime],
    model: dict,
    store_folder: Path,
) -> tuple[list[dict], list[dict]]:
    start, end = window
    win = {"start": start.isoformat(), "end": end.isoformat()}
    date = end.strftime("%Y-%m-%d")
    retain = (end + timedelta(days=EVIDENCE_DAYS)).isoformat()
    shelf_obs, evidence = [], []
    facings = {f.id: f for f in fixture.facings}
    for r in reads:
        f = facings[r.facing]
        location = {"zone": "aisle-1", "fixture": fixture.id, "shelf": f.shelf, "facing": f.id, "camera": fixture.camera}
        refs = []
        if r.status in ("low_stock", "out_of_stock") or r.flags:
            ev_id = f"ev-{f.id}-{end:%H%M}"
            ok, jpg = cv2.imencode(".jpg", crop(image, _pad(f.region, image)), [cv2.IMWRITE_JPEG_QUALITY, 88])
            data = jpg.tobytes()
            rel = f"evidence/{date}/{ev_id}.jpg"
            path = store_folder / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            evidence.append(
                make_record(
                    "Evidence",
                    store=STORE,
                    device="evidence",
                    id=ev_id,
                    subject=ev_id,
                    time=end,
                    model=model,
                    source_kind=SOURCE_KIND,
                    data={
                        "window": win,
                        "location": location,
                        "mediaType": "image/jpeg",
                        "uri": rel,
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "redaction": "cropped_to_shelf",
                        "retainUntil": retain,
                        "accessRoles": EVIDENCE_ROLES,
                    },
                )
            )
            refs.append(ev_id)
        data = {
            "window": win,
            "location": location,
            "status": r.status,
            "fillLevel": r.fill,
            "planogramGtin": f.gtin,
            "confidence": r.confidence,
        }
        if r.observed_gtin:
            data["observedGtin"] = r.observed_gtin
        if r.flags:
            data["flags"] = r.flags
        if refs:
            data["evidence"] = refs
        shelf_obs.append(
            make_record(
                "ShelfObservation",
                store=STORE,
                device=fixture.camera,
                id=f"so-{f.id}-{end:%H%M}",
                subject=f.id,
                time=end,
                model=model,
                source_kind=SOURCE_KIND,
                data=data,
            )
        )
    return shelf_obs, evidence
