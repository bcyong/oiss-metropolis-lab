"""What a testcase's ground truth holds: each track's frames, and how many shoppers it
puts on the floor plan frame by frame. A truth count that never changes can be right (the
same shoppers stay in view) or a sign the tracks cover only some shoppers, so this lists
the tracks to tell which.
"""

from __future__ import annotations

import numpy as np

from lab.perceive.dataset import Scenario
from lab.perceive.store import FloorFrame


def runs(values: list[int]) -> list[tuple[int, int, int]]:
    """(first frame, last frame, value) for each stretch of equal values."""
    out: list[tuple[int, int, int]] = []
    for i, v in enumerate(values):
        if out and out[-1][2] == v and out[-1][1] == i - 1:
            out[-1] = (out[-1][0], i, v)
        else:
            out.append((i, i, v))
    return out


def summarize(scenario: Scenario) -> dict:
    gt = scenario.ground_truth
    if gt is None:
        raise ValueError(f"{scenario.name} has no ground truth")
    frame = FloorFrame.from_bounds(scenario.floor_bounds)
    tracks = []
    for t in gt.tracks:
        frames = np.sort(t.frames)
        missing = int(frames[-1] - frames[0] + 1 - len(np.unique(frames))) if len(frames) else 0
        inside = frame.contains(frame.to_plan(t.xy))
        tracks.append(
            {
                "id": t.id,
                "entries": int(len(frames)),
                "first": int(frames[0]),
                "last": int(frames[-1]),
                "missingFrames": missing,
                "offFloor": int((~inside).sum()),
            }
        )
    n = gt.start_frame + gt.frames
    tracked, on_floor = [], []
    for f in range(n):
        pts = gt.at(f)
        tracked.append(len(pts))
        on_floor.append(int(frame.contains(frame.to_plan(pts)).sum()) if len(pts) else 0)
    return {
        "testcase": scenario.name,
        "frames": n,
        "fps": gt.fps,
        "tracks": tracks,
        "tracked": runs(tracked),
        "onFloor": runs(on_floor),
    }


def markdown(s: dict) -> str:
    fps = s["fps"]
    lines = [
        f"# {s['testcase']}: ground truth",
        "",
        f"{s['frames']} frames at {fps:g} fps ({s['frames'] / fps:.1f} s), {len(s['tracks'])} tracks.",
        "",
        "| Track | Entries | First frame | Last frame | Frames missing in between | Points off the floor area |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {t['id']} | {t['entries']} | {t['first']} | {t['last']} | {t['missingFrames']} | {t['offFloor']} |"
        for t in s["tracks"]
    ]
    lines += ["", "Shoppers the tracks put on the floor area, frame by frame:", "", "| Frames | Seconds | Shoppers |", "|---|---|---|"]
    lines += [f"| {a}-{b} | {a / fps:.1f}-{(b + 1) / fps:.1f} | {v} |" for a, b, v in s["onFloor"]]
    return "\n".join(lines) + "\n"
