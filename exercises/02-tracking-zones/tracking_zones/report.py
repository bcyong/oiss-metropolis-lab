"""Score the lab's store KPIs against the same KPIs computed from ground-truth tracks.

Both sides go through the same zone analytics, so a difference is down to detection and
tracking, not to how a metric is defined. The report gives, per window and zone, each
metric as lab / truth, and per metric the mean absolute error over all of them: the
error table a retailer would ask a people-counting vendor for before trusting its
traffic and wait numbers for staffing.
"""

from __future__ import annotations

import numpy as np

METRICS = ["traffic", "avgOccupancy", "peakOccupancy", "avgDwellSeconds", "queueLength", "avgWaitSeconds"]


def compare(lab_rows: list[dict], truth_rows: list[dict] | None) -> dict:
    truth = {(r["start"], r["zone"]): r for r in truth_rows or []}
    rows, errors = [], {m: [] for m in METRICS}
    for r in lab_rows:
        t = truth.get((r["start"], r["zone"]))
        row = {"start": r["start"].isoformat(timespec="seconds"), "end": r["end"].isoformat(timespec="seconds"), "zone": r["zone"], "lab": r["metrics"]}
        if t is not None:
            row["truth"] = t["metrics"]
            for m in METRICS:
                if m in r["metrics"] and m in t["metrics"]:
                    errors[m].append(abs(r["metrics"][m] - t["metrics"][m]))
        rows.append(row)
    mae = {m: round(float(np.mean(e)), 2) for m, e in errors.items() if e}
    return {"windows": rows, "meanAbsoluteError": mae} if truth_rows is not None else {"windows": rows}


def _cell(row: dict, m: str) -> str:
    a = row["lab"].get(m, "")
    if "truth" not in row:
        return f"{a}"
    b = row["truth"].get(m, "")
    return "" if a == "" and b == "" else f"{a} / {b}"


def markdown(summary: dict) -> str:
    lines = [f"# {summary['scenario']}: store analytics from {summary['source']}", ""]
    lines.append(f"{summary['frames']} frames, {summary['tracks']} tracks.")
    tr = summary.get("tracking")
    if tr:
        lines += [
            "",
            f"Tracking against the ground-truth floor tracks, matched within {tr['threshold']} m:",
            "",
            "| MOTA | MOTP | IDF1 | ID switches | Misses | False positives | Shoppers (truth) | Tracks (lab) |",
            "|---|---|---|---|---|---|---|---|",
            f"| {tr['MOTA']} | {tr['MOTP']} m | {tr['IDF1']} | {tr['idSwitches']} | {tr['misses']} | {tr['falsePositives']} | {tr['truthShoppers']} | {tr['labTracks']} |",
        ]
    k = summary.get("kpis")
    if k:
        mae = k.get("meanAbsoluteError")
        if mae:
            lines += ["", "Mean absolute error of each KPI over all windows and zones:", "", "| " + " | ".join(mae) + " |", "|" + "---|" * len(mae), "| " + " | ".join(str(v) for v in mae.values()) + " |"]
        both = mae is not None
        lines += ["", "Per window and zone" + (" (lab / truth):" if both else ":"), ""]
        shown = [m for m in METRICS if any(m in r["lab"] or m in r.get("truth", {}) for r in k["windows"])]
        lines += ["| Zone | Window | " + " | ".join(shown) + " |", "|---|---|" + "---|" * len(shown)]
        for r in k["windows"]:
            lines.append(f"| {r['zone']} | {r['start'][11:19]} to {r['end'][11:19]} | " + " | ".join(_cell(r, m) for m in shown) + " |")
    return "\n".join(lines) + "\n"
