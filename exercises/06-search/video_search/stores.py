"""The two lab stores exercise 6 writes, and their store layouts.

lab-smartspaces holds the SmartSpaces retail scene and lab-lp the Intel loss prevention clips,
the store names the exercise plan gives them. Exercises 3 and 5 write those stores too, with
real floor plans; exercise 6 needs only a zone and its cameras, so it writes its own small
layout and its days go under out/06-search/, apart from theirs.

Camera positions are placed on the floor plan, not measured: the clips don't say where their
cameras hang, and exercise 6 searches by camera and time, not by floor position.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from lab.oiss import make_record

DATE = "2026-11-17"
TZ = timezone(timedelta(hours=-8))
START = datetime(2026, 11, 17, 9, 0, tzinfo=TZ)
TIMEZONE = "America/Los_Angeles"

SMARTSPACES_STORE = "lab-smartspaces"
INTEL_STORE = "lab-lp"
INTEL_CAMERA = "clip-cam"
ZONE = "sales-floor"

NAMES = {
    SMARTSPACES_STORE: "Lab SmartSpaces retail scene",
    INTEL_STORE: "Lab loss prevention clips",
}


def layout(store: str, cameras: list[str]) -> dict:
    """A one-zone StoreLayout for a lab store, with its cameras spaced along the zone."""
    width, depth = 30.0, 20.0
    cams = []
    for i, cam in enumerate(sorted(cameras)):
        x = width * (i + 1) / (len(cameras) + 1)
        cams.append(
            {
                "id": cam,
                "position": {"x": round(x, 2), "y": depth - 1, "z": 3.5},
                "yaw": -90,
                "pitch": -35,
                "hfov": 90,
                "vfov": 55,
                "range": 15,
                "covers": [ZONE],
            }
        )
    return make_record(
        "StoreLayout",
        store=store,
        device="layout",
        source_kind="space_planning",
        id=f"map-{store}-{DATE}",
        subject=store,
        time=START - timedelta(hours=3),
        data={
            "store": {
                "id": store,
                "name": NAMES.get(store, store),
                "timezone": TIMEZONE,
                "floor": {"width": width, "depth": depth, "units": "m"},
            },
            "zones": [
                {
                    "id": ZONE,
                    "name": "Sales floor",
                    "kind": "other",
                    "polygon": [{"x": 0, "y": 0}, {"x": width, "y": 0}, {"x": width, "y": depth}, {"x": 0, "y": depth}],
                }
            ],
            "cameras": cams,
        },
    )
