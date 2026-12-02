"""Score search against the Intel clips' own descriptions, and the captions against them too.

The Intel dataset gives one human-written description per clip. A query's known answers are the
clips whose description matches a pattern (for "puts an item back", a description that says the
shopper put something back). Search never sees the descriptions; it searches the VLM's captions.
So the score asks: from the captions alone, does search find the clips a person would?

  precision@k  share of the top k hits that are known answers
  recall@k     share of the known answers found in the top k
  hit rate     share of queries with at least one known answer in the top k

The caption check embeds each caption and its clip's description and compares their similarity
with that of random caption and description pairs. A captioner that describes the clip should
score well above the random baseline.

The patterns are a first guess at how the descriptions are worded. Read a few with
`python -m video_search inspect-intel` and adjust QUERIES if they miss.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .index import Index
from .stores import INTEL_STORE

QUERIES: dict[str, str] = {
    "a shopper puts an item back on the shelf": r"\b(put|puts|putting|place[sd]?|placing|return(s|ed|ing)?)\b[^.]*\bback\b|\breturn(s|ed|ing)? (it|the|an?)\b",
    "a shopper picks up an item and looks at it": r"\bpick(s|ed|ing)? up\b|\b(look(s|ed|ing)?|examin\w*|inspect\w*)\b",
    "a shopper puts an item in a bag, pocket or jacket": r"\b(bag|pocket|purse|backpack|jacket|coat)\b",
    "a shopper puts items in a cart or basket": r"\b(cart|trolley|basket)\b",
    "a shopper pays at the checkout": r"\b(checkout|check out|register|cashier|counter|pay(s|ing)?)\b",
}


@dataclass
class QueryScore:
    query: str
    known: int
    precision: float
    recall: float
    hit: bool


def score_search(index: Index, role: str = "asset_protection", k: int = 5) -> list[QueryScore]:
    rows = index.db.execute("SELECT evidence_id, description FROM chunks WHERE store = ? AND description IS NOT NULL", (INTEL_STORE,)).fetchall()
    scores = []
    for query, pattern in QUERIES.items():
        truth = {r["evidence_id"] for r in rows if re.search(pattern, r["description"], re.I)}
        if not truth:
            continue
        hits = [h["evidenceId"] for h in index.search(query, role, store=INTEL_STORE, limit=max(k, 1))["hits"]][:k]
        found = len(truth & set(hits))
        scores.append(QueryScore(query, len(truth), found / max(1, len(hits)), found / len(truth), found > 0))
    return scores


def caption_check(index: Index, seed: int = 0) -> dict[str, float] | None:
    rows = index.db.execute(
        "SELECT caption, description FROM chunks WHERE store = ? AND description IS NOT NULL AND caption != ''", (INTEL_STORE,)
    ).fetchall()
    if len(rows) < 2:
        return None
    emb = index.embedder
    caps = emb.embed([r["caption"] for r in rows], "passage")
    descs = emb.embed([r["description"] for r in rows], "passage")
    matched = float(np.mean(np.sum(caps * descs, axis=1)))
    perm = np.random.default_rng(seed).permutation(len(rows))
    perm = np.where(perm == np.arange(len(rows)), np.roll(perm, 1), perm)
    random = float(np.mean(np.sum(caps * descs[perm], axis=1)))
    return {"clips": len(rows), "matched": round(matched, 3), "random": round(random, 3)}


def report(index: Index, k: int = 5) -> str:
    lines = [f"# Exercise 6: search scored against the Intel descriptions", "", f"Index: {index.path.name}, embedder {index.meta('embedder')}, top {k}.", ""]
    scores = score_search(index, k=k)
    if scores:
        lines += ["| Query | Known answers | Precision@k | Recall@k | Hit |", "|---|---|---|---|---|"]
        for s in scores:
            lines.append(f"| {s.query} | {s.known} | {s.precision:.2f} | {s.recall:.2f} | {'yes' if s.hit else 'no'} |")
        lines += ["", f"Hit rate: {sum(s.hit for s in scores)} of {len(scores)} queries."]
    else:
        lines.append("No query matched any Intel description. Check QUERIES against `inspect-intel`.")
    check = caption_check(index)
    if check:
        lines += ["", f"Caption check over {check['clips']} clips: caption-to-own-description similarity "
                  f"{check['matched']}, against {check['random']} for random pairs."]
    return "\n".join(lines) + "\n"


def write_report(index: Index, out: Path, k: int = 5) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "intel-search-score.md"
    path.write_text(report(index, k))
    (out / "intel-search-score.json").write_text(
        json.dumps({"queries": [s.__dict__ for s in score_search(index, k=k)], "captions": caption_check(index)}, indent=2) + "\n"
    )
    return path
