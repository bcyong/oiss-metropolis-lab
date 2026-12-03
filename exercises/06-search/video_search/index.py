"""The search index: chunk captions, people counts and embeddings, plus OISS records, in SQLite.

Embeddings sit next to their chunk as float32 blobs, and a search scores the chunks that pass
its filters (store, camera, time range, the caller's role) with one matrix product. That is
exact nearest-neighbour search, quick at lab scale (tens of thousands of chunks). A larger
index would move the vectors into an approximate index such as sqlite-vec or Milvus, which is
what VSS uses.

Captions stay in the lab: OISS 0.3 has no record type made for them, so the index keys each
caption by its chunk's Evidence id, and the Evidence record is what leaves the lab.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .embed import Embedder, embedder_named
from .roles import allows, can_view

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
  evidence_id TEXT PRIMARY KEY,
  store TEXT NOT NULL, camera TEXT NOT NULL, zone TEXT NOT NULL,
  start TEXT NOT NULL, end TEXT NOT NULL, start_ts REAL NOT NULL, end_ts REAL NOT NULL,
  clip TEXT NOT NULL, sha256 TEXT NOT NULL, redaction TEXT NOT NULL, access_roles TEXT NOT NULL,
  caption TEXT NOT NULL, captioner TEXT NOT NULL, dropped_sentences INTEGER NOT NULL,
  people_peak INTEGER NOT NULL, people_mean REAL NOT NULL,
  source TEXT NOT NULL, source_ref TEXT NOT NULL, description TEXT,
  embedding BLOB
);
CREATE INDEX IF NOT EXISTS chunks_time ON chunks (store, start_ts);
CREATE TABLE IF NOT EXISTS records (
  type TEXT NOT NULL, id TEXT NOT NULL, store TEXT NOT NULL, subject TEXT NOT NULL, zone TEXT,
  time_ts REAL NOT NULL, start_ts REAL NOT NULL, end_ts REAL NOT NULL, privacy TEXT NOT NULL,
  json TEXT NOT NULL,
  PRIMARY KEY (type, id)
);
CREATE INDEX IF NOT EXISTS records_time ON records (store, start_ts);
"""

DAY_FILES = ("shelf-observations.jsonl", "zone-metrics.jsonl", "shopper-paths.jsonl", "evidence.jsonl", "incidents.jsonl", "tasks.jsonl")


def ts(value: str | datetime) -> float:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError(f"time {value} needs a UTC offset, such as 2026-11-17T09:30:00-08:00")
    return value.timestamp()


@dataclass
class ChunkRow:
    evidence_id: str
    store: str
    camera: str
    zone: str
    start: str
    end: str
    clip: str  # path of the stored clip, relative to the index's folder
    sha256: str
    redaction: str
    access_roles: list[str]
    caption: str
    captioner: str
    dropped_sentences: int
    people_peak: int
    people_mean: float
    source: str
    source_ref: str
    description: str | None = None


class Index:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The MCP server answers tool calls on worker threads; the index is read-only there.
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._embedder: Embedder | None = None

    # -- building ---------------------------------------------------------------

    def meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_embedder(self, embedder: Embedder) -> None:
        """Every vector in one index comes from one embedder; mixing them would make scores meaningless."""
        current = self.meta("embedder")
        has_vectors = self.db.execute("SELECT 1 FROM chunks WHERE embedding IS NOT NULL LIMIT 1").fetchone()
        if current and current != embedder.name and has_vectors:
            raise ValueError(
                f"{self.path} holds vectors from {current}. To use {embedder.name}, delete the file "
                "and index every source into it again."
            )
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('embedder', ?)", (embedder.name,))
        self.db.commit()
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            name = self.meta("embedder")
            if not name:
                raise ValueError(f"{self.path} has no chunks yet. Build it with `python -m video_search index`.")
            self._embedder = embedder_named(name)
        return self._embedder

    def clear_store(self, store: str, source: str) -> None:
        self.db.execute("DELETE FROM chunks WHERE store = ? AND source = ?", (store, source))
        self.db.execute("DELETE FROM records WHERE store = ? AND type = 'oiss.Evidence'", (store,))
        self.db.commit()

    def add_chunks(self, rows: list[ChunkRow]) -> None:
        # A chunk without a caption gets no vector, so only captions are embedded.
        captioned = [r for r in rows if r.caption]
        vectors = iter(self.embedder.embed([r.caption for r in captioned], "passage") if captioned else [])
        for r in rows:
            v = next(vectors) if r.caption else None
            self.db.execute(
                "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    r.evidence_id, r.store, r.camera, r.zone, r.start, r.end, ts(r.start), ts(r.end),
                    r.clip, r.sha256, r.redaction, json.dumps(r.access_roles), r.caption, r.captioner,
                    r.dropped_sentences, r.people_peak, r.people_mean, r.source, r.source_ref, r.description,
                    None if v is None else np.asarray(v, np.float32).tobytes(),
                ),
            )
        self.db.commit()

    def add_records(self, records: Iterable[dict[str, Any]]) -> int:
        n = 0
        for rec in records:
            data = rec.get("data") or {}
            window = data.get("window") or {}
            t = ts(rec["time"])
            zone = (data.get("location") or {}).get("zone")
            self.db.execute(
                "INSERT OR REPLACE INTO records VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    rec["type"], rec["id"], rec["oissstore"], rec["subject"], zone, t,
                    ts(window["start"]) if "start" in window else t, ts(window["end"]) if "end" in window else t,
                    rec["oissprivacy"], json.dumps(rec, separators=(",", ":")),
                ),
            )
            n += 1
        self.db.commit()
        return n

    def add_days(self, folder: Path) -> int:
        """Index every OISS store day under folder (any exercise's out/ folder, or fixtures/)."""
        n = 0
        for day in sorted(p.parent for p in Path(folder).rglob("store-layout.json")):
            for name in DAY_FILES:
                f = day / name
                if f.exists():
                    n += self.add_records(json.loads(line) for line in f.read_text().splitlines() if line.strip())
        return n

    # -- reading ------------------------------------------------------------------

    def summary(self, role: str) -> dict[str, Any]:
        stores = []
        for row in self.db.execute(
            "SELECT store, MIN(start) AS first, MAX(end) AS last, COUNT(*) AS chunks, GROUP_CONCAT(DISTINCT camera) AS cameras "
            "FROM chunks GROUP BY store ORDER BY store"
        ):
            stores.append({"store": row["store"], "chunks": row["chunks"], "cameras": sorted(row["cameras"].split(",")),
                           "from": row["first"], "to": row["last"]})
        records = [
            {"store": r["store"], "type": r["type"], "count": r["n"], "visible": allows(role, r["privacy"])}
            for r in self.db.execute("SELECT store, type, privacy, COUNT(*) AS n FROM records GROUP BY store, type, privacy ORDER BY store, type")
        ]
        return {"role": role, "embedder": self.meta("embedder"), "video": stores, "records": records}

    def search(
        self,
        question: str,
        role: str,
        start: str | None = None,
        end: str | None = None,
        store: str | None = None,
        camera: str | None = None,
        order: str = "relevance",
        limit: int = 5,
    ) -> dict[str, Any]:
        """Chunks that best match a question, or the busiest chunks with order=people, that the role may view."""
        where, args = ["1=1"], []
        if store:
            where.append("store = ?"); args.append(store)
        if camera:
            where.append("camera = ?"); args.append(camera)
        if start:
            where.append("end_ts > ?"); args.append(ts(start))
        if end:
            where.append("start_ts < ?"); args.append(ts(end))
        rows = self.db.execute(f"SELECT * FROM chunks WHERE {' AND '.join(where)}", args).fetchall()
        visible = [r for r in rows if can_view(role, json.loads(r["access_roles"]))]
        hidden = len(rows) - len(visible)

        if order == "people":
            scored = [(float(r["people_peak"]), r) for r in visible]
        elif order == "time":
            scored = [(-r["start_ts"], r) for r in visible]
        else:
            with_vec = [r for r in visible if r["embedding"]]
            if with_vec and question.strip():
                q = self.embedder.embed([question], "query")[0]
                m = np.stack([np.frombuffer(r["embedding"], np.float32) for r in with_vec])
                scored = list(zip((m @ q).tolist(), with_vec))
            else:
                scored = []
        scored.sort(key=lambda s: (-s[0], s[1]["start_ts"], s[1]["evidence_id"]))
        hits = [
            {
                "evidenceId": r["evidence_id"], "store": r["store"], "camera": r["camera"], "zone": r["zone"],
                "start": r["start"], "end": r["end"], "score": round(score, 4) if order == "relevance" else None,
                "caption": r["caption"],
                "peoplePeak": r["people_peak"], "peopleMean": r["people_mean"], "clip": r["clip"],
                "redaction": r["redaction"],
            }
            for score, r in scored[: max(1, min(limit, 50))]
        ]
        out: dict[str, Any] = {"order": order, "hits": hits, "searched": len(visible)}
        if hidden:
            out["notVisible"] = f"{hidden} chunks in range are restricted to roles other than {role}"
        return out

    def records_at(
        self,
        role: str,
        store: str,
        at: str | None = None,
        start: str | None = None,
        end: str | None = None,
        zone: str | None = None,
        types: list[str] | None = None,
        order_by_metric: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """OISS records in a store whose window covers a time, or overlaps a time range, that the role may read."""
        if at:
            lo = hi = ts(at)
        elif start and end:
            lo, hi = ts(start), ts(end)
        else:
            raise ValueError("give at, or both start and end")
        where, args = ["store = ?", "end_ts >= ?", "start_ts <= ?"], [store, lo, hi]
        if zone:
            where.append("zone = ?"); args.append(zone)
        if types:
            names = [t if t.startswith("oiss.") else f"oiss.{t}" for t in types]
            where.append(f"type IN ({','.join('?' * len(names))})"); args += names
        rows = self.db.execute(f"SELECT * FROM records WHERE {' AND '.join(where)} ORDER BY start_ts, id", args).fetchall()
        readable = []
        hidden = 0
        for r in rows:
            rec = json.loads(r["json"])
            ok = allows(role, r["privacy"])
            if ok and rec["type"] == "oiss.Evidence":
                ok = can_view(role, rec["data"].get("accessRoles", []))
            if ok:
                readable.append(rec)
            else:
                hidden += 1
        if order_by_metric:
            readable.sort(key=lambda rec: -float((rec["data"].get("metrics") or {}).get(order_by_metric, float("-inf"))))
        out: dict[str, Any] = {"count": len(readable), "records": [_slim(rec) for rec in readable[: max(1, min(limit, 200))]]}
        if len(readable) > limit:
            out["truncated"] = f"showing {limit} of {len(readable)}; narrow the time range or the types"
        if hidden:
            out["notVisible"] = f"{hidden} records are above what {role} may read"
        return out

    def chunk(self, evidence_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM chunks WHERE evidence_id = ?", (evidence_id,)).fetchone()

    def known_ids(self) -> set[str]:
        ids = {r[0] for r in self.db.execute("SELECT evidence_id FROM chunks")}
        return ids | {r[0] for r in self.db.execute("SELECT id FROM records")}


def _slim(rec: dict[str, Any]) -> dict[str, Any]:
    """A record as an agent reads it: id, type, time and data, without the envelope's plumbing."""
    data = {k: v for k, v in rec["data"].items() if k != "provenance"}
    prov = rec["data"].get("provenance") or {}
    if prov.get("model"):
        data["model"] = prov["model"]
    return {"id": rec["id"], "type": rec["type"].removeprefix("oiss."), "time": rec["time"], "subject": rec["subject"], "data": data}
