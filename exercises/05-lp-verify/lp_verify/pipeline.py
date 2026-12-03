"""Verify flagged clips with a VLM and write what it backs as OISS Incidents with Evidence.

    candidate clip -> blur faces (PeopleNet) -> sample frames -> VLM verdict
        yes -> Evidence (the blurred clip) + Incident (status open) in the lab-lp store day
        no  -> review log only, outside OISS

Each candidate also gets a line in alerts.jsonl with what OISS v0.2 has no field for: the
trigger, the model's reason and the point it marked. That is the spec gap this exercise is
meant to make you feel; the Incident's summary is the only place for it in v0.2.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import intel, retailaction, store
from .redact import Clip, Detector, read_clip, redact, sample, write_clip
from .vlm import CONCEAL_PROMPT, MAX_FRAMES, SWEEP_PROMPT, Checker, Verdict, safe_summary


@dataclass
class Candidate:
    source: str  # "intel" or "retailaction"
    clip_id: str
    video: Path
    trigger: str  # incidentType the trigger proposes
    rule: str  # what fired, in words
    truth: bool  # what the dataset's own labels say
    truth_note: str
    min_takes: int | None = None


@dataclass
class Outcome:
    candidate: Candidate
    when: datetime
    seconds: float
    verdict: Verdict | None
    incident_id: str | None = None
    evidence_id: str | None = None
    blurred: int = 0
    frames: list = field(default_factory=list)  # sampled blurred frames, for the MCAP and the feed

    @property
    def backed(self) -> bool:
        return self.verdict is not None and self.verdict.verdict


def intel_candidates(root: Path) -> list[Candidate]:
    return [
        Candidate("intel", c.id, c.video, "other", "every Intel clip is a candidate, as if an in-aisle camera rule fired",
                  False, f"an innocent control: {c.description}")
        for c in intel.find_clips(root)
    ]


def retailaction_candidates(root: Path, rule: retailaction.SweepRule, controls: int) -> list[Candidate]:
    sweeps, singles = retailaction.candidates(retailaction.find_samples(root), rule, controls)
    out = []
    for s in sweeps + singles:
        sweep = s in sweeps
        out.append(
            Candidate(
                "retailaction", s.id, s.video, "shelf_sweep",
                f"{len(s.takes)} takes within {rule.radius} of the frame" if sweep else "control: a single take, standing in for a detector's false alarm",
                sweep, f"labels: {len(s.takes)} take(s), {len(s.actions)} action(s)", rule.min_takes,
            )
        )
    return out


def _summary(c: Candidate, v: Verdict) -> str:
    fallback = (
        f"Several items were taken from one shelf spot in a short span ({v.takes} by the model's count)."
        if c.trigger == "shelf_sweep"
        else "An item appears to go into a bag, pocket or clothing rather than a basket or cart."
    )
    return safe_summary(v.reason, fallback)


def run(
    candidates: list[Candidate],
    *,
    out: Path,
    detector: Detector,
    detector_model: dict,
    checker: Checker,
    frames_per_clip: int = MAX_FRAMES,
    blur_mode: str = "faces",
    progress: Callable[[str], None] = print,
) -> tuple[list[Outcome], Path]:
    """Verify every candidate and write a run the way exercises 1 to 3 do: the lab-lp day and its
    evidence clips under out/oiss/, the report and logs under out/reports/. Returns outcomes and
    the day folder."""
    day = store.new_day()
    oiss = out / "oiss"
    store_dir = oiss / store.STORE
    outcomes: list[Outcome] = []
    for i, c in enumerate(candidates):
        when = store.slot(i, len(candidates))
        clip: Clip = read_clip(c.video)
        blurred, count = redact(clip, detector, blur_mode)
        picked = sample(blurred, frames_per_clip)
        frames = [f for _, f in picked]
        prompt = (SWEEP_PROMPT if c.min_takes is not None else CONCEAL_PROMPT).format(n=len(frames))
        verdict = checker.ask(prompt, frames, c.min_takes)
        o = Outcome(c, when, blurred.seconds, verdict, blurred=count, frames=picked)
        if o.backed:
            n = len([x for x in outcomes if x.backed]) + 1
            o.evidence_id = f"ev-{store.DATE}-{n:03d}"
            o.incident_id = f"inc-{store.DATE}-{n:03d}"
            sha = write_clip(blurred, store_dir / "evidence" / store.DATE / f"{o.evidence_id}.mp4")
            camera = store.CAMERAS[c.source]
            day.add(store.evidence(id=o.evidence_id, camera=camera, start=when, seconds=blurred.seconds, sha256=sha, redactor=detector_model))
            day.add(
                store.incident(
                    id=o.incident_id, incident_type=c.trigger, camera=camera, start=when, seconds=blurred.seconds,
                    confidence=verdict.confidence, summary=_summary(c, verdict), evidence_id=o.evidence_id,
                    model={"name": checker.name, "version": checker.model},
                )
            )
        word = "skipped (VLM off)" if verdict is None else ("yes" if verdict.verdict else "no")
        progress(f"[{i + 1}/{len(candidates)}] {c.source} {c.clip_id}: {word}" + (f" -> {o.incident_id}" if o.incident_id else ""))
        outcomes.append(o)

    folder = day.write(oiss)
    _write_logs(outcomes, out / "reports", checker)
    return outcomes, folder


def _write_logs(outcomes: list[Outcome], out: Path, checker: Checker) -> None:
    out.mkdir(parents=True, exist_ok=True)
    alerts, review = [], []
    for o in outcomes:
        c, v = o.candidate, o.verdict
        line = {
            "time": o.when.isoformat(),
            "source": c.source,
            "clip": c.clip_id,
            "trigger": {"incidentType": c.trigger, "rule": c.rule},
            "verdict": None if v is None else ("yes" if v.verdict else "no"),
            "vlm": None if v is None else {"model": v.model, "confidence": v.confidence, "reason": v.reason, "takes": v.takes, "point": v.point, "cached": v.cached},
            "truth": {"positive": c.truth, "from": c.truth_note},
            "incident": o.incident_id,
            "evidence": o.evidence_id,
            "regionsBlurred": o.blurred,
        }
        alerts.append(line)
        if not o.backed:
            review.append(line)
    (out / "alerts.jsonl").write_text("".join(json.dumps(a) + "\n" for a in alerts))
    (out / "review-log.jsonl").write_text("".join(json.dumps(a) + "\n" for a in review))
    (out / "report.md").write_text(report(outcomes, checker))


def _precision(rows: list[Outcome]) -> tuple[int, int]:
    return sum(o.candidate.truth for o in rows), len(rows)


def report(outcomes: list[Outcome], checker: Checker) -> str:
    def pct(a: int, b: int) -> str:
        return "n/a" if b == 0 else f"{100 * a / b:.0f}% ({a} of {b})"

    lines = ["# Loss prevention verification", "", f"VLM: {checker.name} (`{checker.model}`) on {checker.server}, mode {checker.mode}.", ""]
    lines += ["| Source | Candidates | Precision without the VLM | Precision with the VLM | Recall with the VLM |", "|---|---|---|---|---|"]
    for source in ("intel", "retailaction", None):
        rows = [o for o in outcomes if source is None or o.candidate.source == source]
        if not rows:
            continue
        judged = [o for o in rows if o.verdict is not None]
        yes = [o for o in judged if o.verdict.verdict]
        positives = [o for o in judged if o.candidate.truth]
        lines.append(
            f"| {source or 'All'} | {len(rows)} | {pct(*_precision(rows))} | {pct(*_precision(yes))} | "
            f"{pct(sum(o.verdict.verdict for o in positives), len(positives))} |"
        )
    lines += [
        "",
        "Without the VLM every candidate would become an Incident for a person to review. With it, only the",
        "clips it backs do; the rest go to review-log.jsonl. Truth comes from each dataset's own labels:",
        "RetailAction's take labels, and Intel's descriptions, none of which shows a concealment, so every",
        "Intel clip is an innocent control that only counts false alarms.",
        "",
        f"Incidents written: {sum(o.backed for o in outcomes)}. Clips the VLM couldn't answer: "
        f"{sum(o.verdict is None for o in outcomes)}.",
        "",
    ]
    return "\n".join(lines)
