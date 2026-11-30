"""Per-camera floor corrections: a steady step, in plan meters, added to every point a camera
puts on the floor.

A camera whose recorded pose is a little off puts every shopper the same distance to one
side. Exercise 1's `align` command measures that step against ground truth on one clip and
saves it here, and runs on other clips of the same site apply it. A correction learned on
one clip only holds where it was seen; check it on another clip before trusting it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FloorOffsets:
    steps: dict[str, tuple[float, float]] = field(
        default_factory=dict
    )  # camera -> (dx, dy) in plan meters
    learned_from: str = ""
    note: str = ""

    def get(self, camera: str) -> tuple[float, float]:
        return self.steps.get(camera, (0.0, 0.0))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "learnedFrom": self.learned_from,
            "note": self.note,
            "cameras": {
                cam: {"dx": dx, "dy": dy}
                for cam, (dx, dy) in sorted(self.steps.items())
            },
        }
        path.write_text(json.dumps(body, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "FloorOffsets":
        body = json.loads(Path(path).read_text())
        steps = {
            cam: (float(v["dx"]), float(v["dy"]))
            for cam, v in body.get("cameras", {}).items()
        }
        return cls(steps, body.get("learnedFrom", ""), body.get("note", ""))
