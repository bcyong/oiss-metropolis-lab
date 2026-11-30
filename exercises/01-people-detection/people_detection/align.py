"""Is each camera in step and in place? Score each camera's own floor points against the
ground truth with its frames shifted earlier and later.

A camera whose points line up with the tracks only after a shift is out of step with the
others. One that no shift helps, but whose points sit off the tracks in a steady direction,
has calibration that doesn't match the floor. Cameras are scored on their own, before any
merge, so one camera's error can't hide behind another's.
"""

from __future__ import annotations

import numpy as np

from lab.perceive.dataset import Scenario
from lab.perceive.occupancy import Placement, floor_points
from lab.perceive.offsets import FloorOffsets
from lab.perceive.store import FloorFrame

RADIUS = 0.75  # meters, as in the score
MIN_GAIN = 0.2  # share of points newly within RADIUS for a shift to count
MIN_GAIN_M = 0.3  # or meters off the median distance
MIN_STEP = 0.5  # meters: a smaller step is left uncorrected


def align(
    scenario: Scenario,
    detector,
    frames: int = 45,
    max_shift: int = 15,
    stride: int = 1,
    placement: Placement = Placement(),
    ignore=None,
    offsets: FloorOffsets | None = None,
    log=print,
) -> list[dict]:
    """offsets, when given, are applied first, to check a correction on another clip."""
    gt = scenario.ground_truth
    if gt is None:
        raise ValueError(f"{scenario.name} has no ground truth to align against")
    cams = {c.name: c for c in scenario.cameras}
    floor = FloorFrame.from_bounds(scenario.floor_bounds)
    seen: dict[str, list[tuple[int, float, float]]] = {name: [] for name in cams}
    for frame_no, images in scenario.frames(stride=stride, limit=frames):
        dets = {}
        for name, image in images.items():
            boxes, _ = detector.infer(image)
            if ignore is not None:
                boxes, _ = ignore.split(name, boxes)
            dets[name] = boxes
        for cam, x, y, *_ in floor_points(dets, cams, floor, placement, offsets=offsets):
            seen[cam].append((frame_no, x, y))
    log(
        f"{scenario.name}: {frames} frames" + (f", every {stride}th" if stride > 1 else "")
        + f", shifts of up to {max_shift} frames each way"
    )

    truth: dict[int, np.ndarray] = {}

    def at(f: int) -> np.ndarray:
        if f not in truth:
            truth[f] = floor.to_plan(gt.at(f)) if f >= 0 else np.empty((0, 2))
        return truth[f]

    def nearest(points, shift):
        out = []
        for f, x, y in points:
            t = at(f + shift)
            if len(t):
                d = t - [x, y]
                i = int(np.argmin(np.hypot(d[:, 0], d[:, 1])))
                out.append(d[i])
        return np.array(out).reshape(-1, 2)

    rows = []
    for cam in sorted(seen):
        pts = seen[cam]
        if not pts:
            rows.append({"camera": cam, "points": 0})
            continue
        by_shift = {}
        for s in range(-max_shift, max_shift + 1):
            d = nearest(pts, s)
            if len(d):
                dist = np.hypot(d[:, 0], d[:, 1])
                by_shift[s] = (float((dist <= RADIUS).mean()), float(np.median(dist)))
        # A shift only counts when it clearly helps: shoppers who stand still match at any shift,
        # so small gains are noise.
        best = max(by_shift, key=lambda s: (by_shift[s][0], -by_shift[s][1], -abs(s)))
        w0, m0 = by_shift[0]
        wb, mb = by_shift[best]
        if wb - w0 < MIN_GAIN and m0 - mb < MIN_GAIN_M:
            best = 0
        off = nearest(pts, 0)
        step = np.median(off, axis=0)
        # how far each point's step strays from the median step: small means a steady offset
        spread = float(np.median(np.hypot(*(off - step).T))) if len(off) else 0.0
        steps = []
        for f, x, y in pts:
            t = at(f)
            if len(t):
                d = t - [x, y]
                dx, dy = d[int(np.argmin(np.hypot(d[:, 0], d[:, 1])))]
                steps.append({"frame": f, "x": round(x, 2), "y": round(y, 2), "dx": round(float(dx), 2), "dy": round(float(dy), 2)})
        rows.append(
            {
                "camera": cam,
                "points": len(pts),
                "bestShift": best,
                "bestShiftS": round(best / scenario.fps, 2),
                "withinAt0": round(by_shift[0][0], 2),
                "withinAtBest": round(by_shift[best][0], 2),
                "medianMAt0": round(by_shift[0][1], 2),
                "medianMAtBest": round(by_shift[best][1], 2),
                # from the camera's point to the nearest track point, so the point sits the other way
                "towardTruthM": [round(float(v), 2) for v in step],
                "spreadM": round(spread, 2),
                "steps": steps,
            }
        )
    return rows


def markdown(scenario: str, model: str, frames: int, rows: list[dict]) -> str:
    lines = [
        f"# {scenario}: is each camera in step and in place? ({model})",
        "",
        f"{frames} frames. Each camera's own floor points against the ground truth, with its frames shifted "
        f"(a shift of +3 compares frame 10 with the truth at frame 13). Within means within {RADIUS} m of a "
        "tracked shopper. Toward truth is the median step, in meters on the floor plan, from a camera's point "
        "to the nearest shopper with no shift, and spread how far a typical point's step strays from it: a "
        "spread well under the step means a steady offset.",
        "",
        "| Camera | Points | Within (no shift) | Median m (no shift) | Best shift | Within (best) | Median m (best) | Toward truth x, y | Spread m |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if not r["points"]:
            lines.append(f"| {r['camera']} | 0 | | | | | | | |")
            continue
        tx, ty = r["towardTruthM"]
        lines.append(
            f"| {r['camera']} | {r['points']} | {r['withinAt0']:.0%} | {r['medianMAt0']} | "
            f"{r['bestShift']:+d} ({r['bestShiftS']:+.2f} s) | {r['withinAtBest']:.0%} | {r['medianMAtBest']} | "
            f"{tx:+.2f}, {ty:+.2f} | {r['spreadM']} |"
        )
    lines += [
        "",
        "A camera that only lines up after a shift is out of step with the others. One that no shift helps, "
        "with a steady step toward the truth, has calibration that doesn't match the floor.",
    ]
    return "\n".join(lines) + "\n"


def steps_markdown(row: dict) -> str:
    """One camera's points frame by frame: where it put a shopper and the step to the nearest one."""
    lines = [
        f"{row['camera']}: each point on the floor plan and the step to the nearest tracked shopper (m)",
        "",
        "| Frame | x | y | Step x | Step y |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {p['frame']} | {p['x']} | {p['y']} | {p['dx']:+.2f} | {p['dy']:+.2f} |" for p in row.get("steps", [])]
    return "\n".join(lines) + "\n"


def learn_offsets(rows: list[dict], scenario: str) -> FloorOffsets:
    """A correction for each camera that is in step but off the tracks by a steady step: at
    least MIN_STEP meters, with a spread under a third of it."""
    steps = {}
    for r in rows:
        if not r.get("points") or r["bestShift"] != 0:
            continue
        dx, dy = r["towardTruthM"]
        size = float(np.hypot(dx, dy))
        if size >= MIN_STEP and r["spreadM"] < size / 3:
            steps[r["camera"]] = (dx, dy)
    return FloorOffsets(
        steps,
        learned_from=scenario,
        note=f"Steady steps toward the ground truth on {scenario}, from python -m people_detection align. "
        "They hold where that clip's shoppers stood; check them on another clip of the site.",
    )
