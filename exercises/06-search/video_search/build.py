"""Build the index: chunk each clip, caption it, write its Evidence, and index it.

    clips -> chunks (blurred clip files, keyframes, people counts)
          -> captions (hosted VLM, appearance filtered out)
          -> Evidence records in an OISS store day under out/06-search/<model>/oiss/<store>/<date>/
          -> chunk rows and embeddings in out/06-search/<model>/index.sqlite

Each chunk's clip is stored at evidence/<evidence id>.mp4 inside its store day, which is the
uri its Evidence record gives, and the record carries the clip's sha256.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Callable

from lab.oiss import Day, make_record

from .caption import Captioner, scrub_appearance
from .chunks import Chunk, split
from .index import ChunkRow, Index
from .people import PeopleDetector
from .roles import EVIDENCE_ROLES
from .sources import Clip
from .stores import DATE, ZONE, layout

RETAIN_DAYS = 90
# OISS 0.3's provenance.sourceKind for the Evidence: a vision model pipeline (detect, blur,
# caption, embed) made these clips, as NVIDIA VSS would. vision_model is also the kind the OISS
# demo gives its second look, the other place a VLM reads store video.
SOURCE_KIND = "vision_model"


def evidence_id(clip: Clip, index: int, start) -> str:
    if clip.source == "intel":
        return f"ev-{clip.store}-{clip.path.stem}-{index:02d}".replace("_", "-")[:120]
    return f"ev-{clip.camera}-{start:%H%M%S}"


def evidence_record(chunk: Chunk, detector: PeopleDetector | None) -> dict:
    clip = chunk.clip
    eid = chunk.path.stem
    model = {"name": detector.name, "version": detector.version} if (detector and chunk.redacted) else None
    return make_record(
        "Evidence",
        store=clip.store,
        device=clip.camera,
        source_kind=SOURCE_KIND,
        id=eid,
        subject=eid,
        time=chunk.end,
        model=model,
        data={
            "window": {"start": chunk.start.isoformat(), "end": chunk.end.isoformat()},
            "location": {"zone": ZONE, "camera": clip.camera},
            "mediaType": "video/mp4",
            "uri": f"evidence/{eid}.mp4",
            "sha256": chunk.sha256,
            "redaction": "people_blurred" if chunk.redacted else "none",
            "retainUntil": (chunk.end + timedelta(days=RETAIN_DAYS)).isoformat(),
            "accessRoles": EVIDENCE_ROLES,
        },
    )


def build(
    clips: list[Clip],
    out: Path,
    index: Index,
    detector: PeopleDetector | None,
    captioner: Captioner,
    seconds: float = 60.0,
    keyframes: int = 4,
    limit_seconds: float | None = None,
    h264: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Path]:
    """Index every clip and write one store day per store. Returns the day folder for each store."""
    out = Path(out)
    by_store: dict[str, list[Clip]] = defaultdict(list)
    for c in clips:
        by_store[c.store].append(c)

    folders: dict[str, Path] = {}
    for store, store_clips in by_store.items():
        day = Day(layout(store, sorted({c.camera for c in store_clips})), DATE)
        folder = out / store / DATE
        media = folder / "evidence"
        for source in {c.source for c in store_clips}:
            index.clear_store(store, source)
        for clip in store_clips:
            rows: list[ChunkRow] = []
            for chunk in split(clip, media, evidence_id, detector, seconds, keyframes, limit_seconds=limit_seconds, h264=h264):
                raw = captioner.caption(chunk) if chunk.keyframes else ""
                caption, dropped = scrub_appearance(raw)
                record = evidence_record(chunk, detector)
                day.add(record)
                rows.append(
                    ChunkRow(
                        evidence_id=record["id"], store=store, camera=clip.camera, zone=ZONE,
                        start=chunk.start.isoformat(), end=chunk.end.isoformat(),
                        clip=str(chunk.path.relative_to(index.path.parent)) if chunk.path.is_relative_to(index.path.parent) else str(chunk.path),
                        sha256=chunk.sha256, redaction=record["data"]["redaction"], access_roles=EVIDENCE_ROLES,
                        caption=caption, captioner=captioner.name, dropped_sentences=dropped,
                        people_peak=chunk.people_peak, people_mean=chunk.people_mean,
                        source=clip.source, source_ref=clip.ref, description=clip.description,
                    )
                )
                log(f"  {record['id']}  {chunk.start:%H:%M:%S}-{chunk.end:%H:%M:%S}  people peak {chunk.people_peak}"
                    + (f"  dropped {dropped} appearance sentence(s)" if dropped else ""))
            index.add_chunks(rows)
        folders[store] = day.write(out)
        index.add_days(folders[store])
        log(f"{store}: {day.counts()['evidence.jsonl']} Evidence records in {folders[store]}")
    return folders
