"""reports/summary.md: what the GPU did, how many streams it kept up with, and how closely
DeepStream's output matches exercise 1's."""

from __future__ import annotations

import json
from pathlib import Path

from .adapter import TestcaseResult


def best_real_time(bench: dict | None) -> dict | None:
    """The most streams the GPU processed at least as fast as the cameras send frames."""
    runs = [r for r in (bench or {}).get("runs", []) if r.get("realTime")]
    return max(runs, key=lambda r: r["streams"]) if runs else None


def summary(results: list[TestcaseResult], plan: dict, gpu: dict, bench: dict | None, runs: list[dict]) -> dict:
    best = best_real_time(bench)
    matched = [r.match for r in results if r.match]
    total = {k: sum(m[k] for m in matched) for k in ("referenceBoxes", "deepstreamBoxes", "matched")} if matched else None
    agree = None
    if total and total["referenceBoxes"] and total["deepstreamBoxes"]:
        p = total["matched"] / total["deepstreamBoxes"]
        r = total["matched"] / total["referenceBoxes"]
        agree = {"f1": round(2 * p * r / (p + r), 3) if p + r else 0.0, "recall": round(r, 3), "precision": round(p, 3), **total}
    camera_runs = [x for x in runs if x.get("exit") == 0 and x.get("frames")]
    single = None
    if camera_runs:
        frames = sum(x["frames"] for x in camera_runs if x["pass"] == "detect")
        secs = sum(x["seconds"] for x in camera_runs if x["pass"] == "detect")
        single = round(frames / secs, 1) if secs else None
    return {
        "gpu": gpu.get("gpu"),
        "driver": gpu.get("driver"),
        "deepstream": gpu.get("deepstream"),
        "model": plan.get("model", {}),
        "streams": best["streams"] if best else None,
        # every stream count tried kept up, so the GPU may take more: try --streams with higher counts
        "atLeast": bool(best) and all(r.get("realTime") for r in (bench or {}).get("runs", [])),
        "framesPerSecond": best["framesPerSecond"] if best else None,
        "perStream": best["perStream"] if best else None,
        "cameraFps": (bench or {}).get("cameraFps"),
        "tracker": best.get("tracker") if best else None,
        "oneStreamFps": single,
        "agreement": agree,
        "testcases": [r.__dict__ for r in results],
    }


def pct(v: float | None) -> str:
    return f"{v:.1%}" if v is not None else "not measured"


def markdown(s: dict) -> str:
    m = s["model"]
    lines = ["# Exercise 7: DeepStream summary", "", "## Headline figures", ""]
    lines.append(f"- **GPU:** {s['gpu'] or 'unknown'} (driver {s['driver'] or 'unknown'}, DeepStream {s['deepstream'] or 'unknown'})")
    lines.append(f"- **Model:** {m.get('name', 'PeopleNet')} {m.get('version', '')} on TensorRT, {str(m.get('precision', '')).upper()}")
    if s["streams"]:
        lines.append(
            f"- **Streams in real time:** {'at least ' if s.get('atLeast') else ''}{s['streams']} camera streams at {s['cameraFps']:g} fps or better, "
            f"detector and tracker on every frame"
        )
        lines.append(f"- **Frames per second:** {s['framesPerSecond']:g} in all, {s['perStream']:g} per stream")
    else:
        lines.append("- **Streams in real time:** not measured (run `gpu.py bench`)")
    a = s["agreement"]
    if a:
        lines.append(
            f"- **Match with exercise 1:** {pct(a['f1'])} of person boxes agree with ONNX Runtime's at IoU 0.5 "
            f"({a['matched']} of {a['referenceBoxes']} found, {a['deepstreamBoxes']} DeepStream boxes)"
        )
    else:
        lines.append("- **Match with exercise 1:** not measured (run the `reference` command, then `adapt` again)")
    lines += ["", "## By testcase", "", "| Testcase | Frames | ZoneMetric | ShopperPath | Camera tracks | Box agreement | Floor count MAE |", "|---|---|---|---|---|---|---|"]
    for t in s["testcases"]:
        mt = t.get("match") or {}
        mae = mt.get("floorCountMAE")
        lines.append(
            f"| {t['name']} | {t['frames']} | {t['zone_metrics']} | {t['shopper_paths']} | {t['camera_tracks']} "
            f"| {pct(mt.get('f1')) if mt else 'not measured'} | {mae if mae is not None else 'not measured'} |"
        )
    notes = []
    for t in s["testcases"]:
        for name, p in t["passes"].items():
            if p["rejectedCount"]:
                notes.append(f"- {t['name']} {name} pass: {p['rejectedCount']} messages or boxes left out, such as: {p['rejected'][0]}")
            if p["scaledFromStereoFrame"]:
                notes.append(f"- {t['name']} {name} pass: boxes were in stereo-frame pixels and were scaled to the left sensor")
            if not p["scores"]:
                notes.append(f"- {t['name']} {name} pass: messages carry no detector score, so ZoneMetric has no confidence")
                break
    if notes:
        lines += ["", "## Notes", ""] + sorted(set(notes))
    if s.get("oneStreamFps"):
        lines += ["", f"One camera at a time, with the messages written to disk, ran at {s['oneStreamFps']:g} frames per second."]
    return "\n".join(lines) + "\n"


def write(out: Path, s: dict) -> Path:
    path = out / "reports" / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown(s))
    (out / "reports" / "summary.json").write_text(json.dumps(s, indent=2, default=str) + "\n")
    return path
