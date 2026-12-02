"""Write the example store day in fixtures/: a one-zone store and an hour of ZoneMetric records.

    uv run python -m lab.oiss.example fixtures

It shows the writer end to end and gives CI something to validate. It is not an exercise:
the numbers are made up, and each exercise will write its own store days under out/.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

from .day import Day
from .records import make_record

STORE = "lab-example"
DATE = "2026-11-17"
TZ = timezone(timedelta(hours=-8))
START = datetime(2026, 11, 17, 9, 0, tzinfo=TZ)


def layout() -> dict:
    return make_record(
        "StoreLayout",
        store=STORE,
        device="layout",
        source_kind="space_planning",
        id=f"map-{STORE}-{DATE}",
        subject=STORE,
        time=START - timedelta(hours=3),
        data={
            "store": {
                "id": STORE,
                "name": "Lab example store",
                "timezone": "America/Los_Angeles",
                "floor": {"width": 20, "depth": 12, "units": "m"},
            },
            "zones": [
                {
                    "id": "front-end",
                    "name": "Front end",
                    "kind": "front_end",
                    "polygon": [{"x": 2, "y": 8}, {"x": 18, "y": 8}, {"x": 18, "y": 11}, {"x": 2, "y": 11}],
                }
            ],
            "cameras": [
                {
                    "id": "cam-01",
                    "position": {"x": 10, "y": 6, "z": 3},
                    "yaw": 90,
                    "pitch": -30,
                    "hfov": 90,
                    "vfov": 55,
                    "range": 12,
                    "covers": ["front-end"],
                }
            ],
        },
    )


def day() -> Day:
    d = Day(layout(), DATE)
    traffic = [12, 18, 25, 31]
    for i, count in enumerate(traffic):
        start = START + timedelta(minutes=15 * i)
        end = start + timedelta(minutes=15)
        d.add(
            make_record(
                "ZoneMetric",
                store=STORE,
                device="cam-01",
                source_kind="people_counting",
                id=f"zm-front-end-{end:%H%M}",
                subject="front-end",
                time=end,
                model={"name": "example", "version": "0.1.0"},
                data={
                    "window": {"start": start.isoformat(), "end": end.isoformat()},
                    "location": {"zone": "front-end", "camera": "cam-01"},
                    "metrics": {"traffic": count, "queueLength": count // 6, "openLanes": 2},
                    "confidence": 0.9,
                },
            )
        )
    return d


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out = args[0] if args else "out"
    folder = day().write(out)
    print(f"wrote {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
