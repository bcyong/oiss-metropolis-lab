"""Check people counts and floor positions against a scenario's ground-truth floor tracks.

Two scores, both per frame and then summed over the scenario:
  - counts: people the lab counted in each zone against people the tracks put there
    (mean absolute error and bias, plus the same for each window's avg and peak).
  - positions: each detected person matched to the nearest unmatched track point within
    a match radius, giving precision, recall, F1 and the mean floor-position error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lab.perceive.geometry import point_in_polygon
from lab.perceive.occupancy import FloorPoint, OccupancySeries


@dataclass
class Score:
    frames: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    position_errors: list[float] = field(default_factory=list)
    count_errors: dict[str, list[int]] = field(default_factory=dict)  # detected - truth, per frame
    truth_counts: dict[str, list[int]] = field(default_factory=dict)
    miss_distances: list[float] = field(default_factory=list)  # unmatched detection -> nearest truth
    by_camera: dict[str, list[int]] = field(default_factory=dict)  # camera -> [matched, unmatched]
    at_edge: dict[str, int] = field(default_factory=dict)  # camera -> boxes cut off by the frame edge

    def add(
        self,
        zones: list[dict],
        detected: list[FloorPoint],
        truth_plan: np.ndarray,
        radius: float = 0.75,
        points=(),
    ) -> None:
        """points, floor_points' output, lets the report count each camera's cut-off boxes."""
        self.frames += 1
        for cam, *_, cut in (p for p in points if len(p) > 4):
            if cut:
                self.at_edge[cam] = self.at_edge.get(cam, 0) + 1
        for z in zones:
            poly = [(p["x"], p["y"]) for p in z["polygon"]]
            n_true = sum(point_in_polygon(x, y, poly) for x, y in truth_plan)
            n_det = sum(point_in_polygon(p.x, p.y, poly) for p in detected)
            self.count_errors.setdefault(z["id"], []).append(n_det - n_true)
            self.truth_counts.setdefault(z["id"], []).append(n_true)

        pairs = []
        for i, p in enumerate(detected):
            for j, (x, y) in enumerate(truth_plan):
                d = float(np.hypot(p.x - x, p.y - y))
                if d <= radius:
                    pairs.append((d, i, j))
        used_d, used_t = set(), set()
        for d, i, j in sorted(pairs):
            if i in used_d or j in used_t:
                continue
            used_d.add(i)
            used_t.add(j)
            self.position_errors.append(d)
        for i, p in enumerate(detected):
            hit = i in used_d
            for cam in p.cameras:
                self.by_camera.setdefault(cam, [0, 0])[0 if hit else 1] += 1
            if not hit and len(truth_plan):
                self.miss_distances.append(float(np.min(np.hypot(truth_plan[:, 0] - p.x, truth_plan[:, 1] - p.y))))
        self.tp += len(used_d)
        self.fp += len(detected) - len(used_d)
        self.fn += len(truth_plan) - len(used_t)

    def summary(self, series: OccupancySeries | None = None) -> dict:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        out = {
            "frames": self.frames,
            "precision": round(p, 3),
            "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "meanPositionErrorM": round(float(np.mean(self.position_errors)), 3) if self.position_errors else None,
            "unmatchedNearestTruthM": round(float(np.median(self.miss_distances)), 2) if self.miss_distances else None,
            "byCamera": {
                cam: {"matched": m, "unmatched": u, "atEdge": self.at_edge.get(cam, 0)}
                for cam, (m, u) in sorted(self.by_camera.items())
            },
            "zones": {},
        }
        for zid, errs in self.count_errors.items():
            e = np.array(errs)
            zone = {
                "countMAE": round(float(np.abs(e).mean()), 3),
                "countBias": round(float(e.mean()), 3),
                "meanTruth": round(float(np.mean(self.truth_counts[zid])), 3),
            }
            if series is not None:
                zone["windows"] = []
                truth = self.truth_counts[zid]
                for start, end, idx in series.windows():
                    det = [series.counts[zid][i] for i in idx]
                    tru = [truth[i] for i in idx]
                    zone["windows"].append(
                        {
                            "start": start.isoformat(timespec="seconds"),
                            "end": end.isoformat(timespec="seconds"),
                            "avgOccupancy": [round(float(np.mean(det)), 2), round(float(np.mean(tru)), 2)],
                            "peakOccupancy": [int(max(det)), int(max(tru))],
                        }
                    )
            out["zones"][zid] = zone
        return out


def markdown(name: str, model: str, summary: dict) -> str:
    lines = [
        f"# {name}: {model} against ground truth",
        "",
        f"{summary['frames']} frames. A detection matches a track point within 0.75 m.",
        "",
        "| Precision | Recall | F1 | Mean position error |",
        "|---|---|---|---|",
        f"| {summary['precision']} | {summary['recall']} | {summary['f1']} | "
        f"{summary['meanPositionErrorM'] if summary['meanPositionErrorM'] is not None else 'n/a'} m |",
        "",
        "| Zone | Count MAE | Count bias | Mean people (truth) |",
        "|---|---|---|---|",
    ]
    for zid, z in summary["zones"].items():
        lines.append(f"| {zid} | {z['countMAE']} | {z['countBias']:+} | {z['meanTruth']} |")
    if summary.get("byCamera"):
        near = summary.get("unmatchedNearestTruthM")
        lines += [
            "",
            "Where the unmatched detections come from. A merged person counts for every camera that saw it."
            + (f" Unmatched detections sit a median {near} m from the nearest real shopper." if near is not None else "")
            + " Boxes at the frame edge hold only part of a person, so they join a nearby person instead of counting on their own.",
            "",
            "| Camera | Matched | Unmatched | Boxes at the frame edge |",
            "|---|---|---|---|",
        ]
        for cam, c in summary["byCamera"].items():
            lines.append(f"| {cam} | {c['matched']} | {c['unmatched']} | {c.get('atEdge', 0)} |")
    windows = [(zid, w) for zid, z in summary["zones"].items() for w in z.get("windows", [])]
    if windows:
        lines += ["", "| Zone | Window | avgOccupancy (lab / truth) | peakOccupancy (lab / truth) |", "|---|---|---|---|"]
        for zid, w in windows:
            a, b = w["avgOccupancy"], w["peakOccupancy"]
            lines.append(f"| {zid} | {w['start'][11:19]} to {w['end'][11:19]} | {a[0]} / {a[1]} | {b[0]} / {b[1]} |")
    return "\n".join(lines) + "\n"
