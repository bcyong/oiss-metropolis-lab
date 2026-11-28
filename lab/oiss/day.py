"""Write one store day of OISS records in the OISS simulator's day-folder layout.

Output, under OUT/<store>/<date>/:
  store-layout.json         the StoreLayout record
  shelf-observations.jsonl  ShelfObservation records, in time order
  zone-metrics.jsonl        ZoneMetric records
  shopper-paths.jsonl       ShopperPath records
  evidence.jsonl            Evidence records
  incidents.jsonl           Incident records
  tasks.jsonl               Task records
  manifest.json             record counts and hashes for each file (not an OISS record)
plus OUT/index.json listing every day written there.

The OISS demo reads the same layout, so a lab day can be opened in it. Every record is
checked with the OISS validator before anything is written, and against the day's
StoreLayout: the store must match and every zone, fixture, shelf, facing and camera a
record names must be in the layout.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .validate import InvalidRecord, check
from oiss_validate import Problem

FILES = {
    "oiss.ShelfObservation": "shelf-observations.jsonl",
    "oiss.ZoneMetric": "zone-metrics.jsonl",
    "oiss.ShopperPath": "shopper-paths.jsonl",
    "oiss.Evidence": "evidence.jsonl",
    "oiss.Incident": "incidents.jsonl",
    "oiss.Task": "tasks.jsonl",
}

# location field -> the StoreLayout list that holds those ids
_LOCATION_LISTS = {"zone": "zones", "fixture": "fixtures", "shelf": "shelves", "facing": "facings", "camera": "cameras"}


class Day:
    """Collects one store day of records, then writes them with write()."""

    def __init__(self, layout: dict[str, Any], date: str) -> None:
        check(layout)
        if layout["type"] != "oiss.StoreLayout":
            raise ValueError(f"a day starts from a StoreLayout record, not {layout['type']}")
        self.layout = layout
        self.store = layout["oissstore"]
        self.date = date
        self._known = {
            field: {item["id"] for item in layout["data"].get(kind, [])} for field, kind in _LOCATION_LISTS.items()
        }
        self._records: dict[str, list[dict[str, Any]]] = {t: [] for t in FILES}
        self._ids: dict[str, set[str]] = {t: set() for t in FILES}

    def add(self, record: dict[str, Any]) -> None:
        """Check a record and keep it for this day. Raises InvalidRecord if it doesn't fit."""
        check(record)
        problems = []
        rtype = record["type"]
        if rtype not in FILES:
            problems.append(Problem("type", f"{rtype} belongs in store-layout.json, not in a day's records", "day-type"))
        if record["oissstore"] != self.store:
            problems.append(Problem("oissstore", f"{record['oissstore']} is not this day's store {self.store}", "day-store"))
        for field, value in (record["data"].get("location") or {}).items():
            if field in self._known and value not in self._known[field]:
                problems.append(Problem(f"data.location.{field}", f"{value} is not in the StoreLayout", "day-layout"))
        if rtype in FILES and record["id"] in self._ids[rtype]:
            problems.append(Problem("id", f"{record['id']} is already used by another {rtype}", "day-unique-ids"))
        if problems:
            raise InvalidRecord(record, problems)
        self._records[rtype].append(record)
        self._ids[rtype].add(record["id"])

    def counts(self) -> dict[str, int]:
        return {FILES[t]: len(rs) for t, rs in self._records.items()}

    def write(self, out: Path | str) -> Path:
        """Write the day under out/<store>/<date>/ and add it to out/index.json. Returns the day folder."""
        out = Path(out)
        folder = out / self.store / self.date
        folder.mkdir(parents=True, exist_ok=True)

        texts = {"store-layout.json": json.dumps(self.layout, indent=2) + "\n"}
        for rtype, name in FILES.items():
            records = sorted(self._records[rtype], key=lambda r: (r["time"], r["id"]))
            texts[name] = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)

        manifest = {"store": self.store, "date": self.date, "files": {}}
        for name, text in texts.items():
            (folder / name).write_text(text)
            records = 1 if name == "store-layout.json" else text.count("\n")
            manifest["files"][name] = {
                "records": records,
                "bytes": len(text.encode()),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        index_path = out / "index.json"
        days = json.loads(index_path.read_text())["days"] if index_path.exists() else []
        days = [d for d in days if (d["store"], d["date"]) != (self.store, self.date)]
        days.append({"store": self.store, "date": self.date, "path": f"{self.store}/{self.date}/"})
        days.sort(key=lambda d: (d["store"], d["date"]))
        index_path.write_text(json.dumps({"days": days}, indent=2) + "\n")
        return folder
