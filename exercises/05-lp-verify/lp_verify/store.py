"""The lab-lp store and its OISS Incident and Evidence records.

lab-lp is a made-up one-zone store that holds the loss prevention clips from two public
datasets. Real stores, real people, made-up store: so every record is marked synthetic, as
the OISS identifiers spec asks. The datasets carry no usable times (RetailAction's start at
1970 on purpose), so the clips are laid out one after another on one lab day.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from lab.oiss import Day, make_record

STORE = "lab-lp"
DATE = "2026-11-24"
TZ = timezone(timedelta(hours=-8))
OPEN = datetime(2026, 11, 24, 10, 0, tzinfo=TZ)
SPACING = timedelta(minutes=4)
ZONE = "sales-floor"
RETENTION = timedelta(days=90)
ACCESS_ROLES = ["asset_protection", "store_manager"]
SOURCE_KIND = "loss_prevention"  # OISS 0.3's provenance.sourceKind for the Incidents and their Evidence
CAMERAS = {
    "intel": "cam-aisle",  # Intel clips: wall-mounted, angled views of shoppers
    "retailaction": "cam-shelf-top",  # RetailAction: ceiling camera looking down at a shelf
}


def layout() -> dict:
    return make_record(
        "StoreLayout",
        store=STORE,
        device="layout",
        source_kind="space_planning",
        id=f"map-{STORE}-{DATE}",
        subject=STORE,
        time=OPEN - timedelta(hours=3),
        data={
            "store": {"id": STORE, "name": "Lab loss prevention store", "timezone": "America/Los_Angeles", "floor": {"width": 30, "depth": 20, "units": "m"}},
            "zones": [
                {"id": ZONE, "name": "Sales floor", "kind": "aisle", "polygon": [{"x": 1, "y": 1}, {"x": 29, "y": 1}, {"x": 29, "y": 19}, {"x": 1, "y": 19}]}
            ],
            "cameras": [
                {"id": CAMERAS["intel"], "position": {"x": 2, "y": 10, "z": 3}, "yaw": 0, "pitch": -25, "hfov": 90, "vfov": 55, "range": 15, "covers": [ZONE]},
                {"id": CAMERAS["retailaction"], "position": {"x": 15, "y": 10, "z": 3.5}, "yaw": 0, "pitch": -90, "hfov": 80, "vfov": 60, "range": 6, "covers": [ZONE]},
            ],
        },
    )


def new_day() -> Day:
    return Day(layout(), DATE)


def slot(i: int, count: int = 1) -> datetime:
    """The start of candidate i of count: 4 minutes apart, closer when needed to fit 10 AM to 10 PM."""
    return OPEN + i * min(SPACING, timedelta(hours=12) / max(1, count))


def window(start: datetime, seconds: float) -> dict:
    end = start + timedelta(seconds=max(1.0, seconds))
    return {"start": start.isoformat(), "end": end.isoformat()}


def evidence(*, id: str, camera: str, start: datetime, seconds: float, sha256: str, redactor: dict) -> dict:
    win = window(start, seconds)
    return make_record(
        "Evidence",
        store=STORE,
        device="evidence",
        source_kind=SOURCE_KIND,
        id=id,
        subject=id,
        time=win["end"],
        model=redactor,
        data={
            "window": win,
            "location": {"zone": ZONE, "camera": camera},
            "mediaType": "video/mp4",
            "uri": f"evidence/{DATE}/{id}.mp4",
            "sha256": sha256,
            "redaction": "people_blurred",
            "retainUntil": (start + RETENTION).isoformat(),
            "accessRoles": ACCESS_ROLES,
        },
    )


def incident(*, id: str, incident_type: str, camera: str, start: datetime, seconds: float, confidence: float, summary: str, evidence_id: str, model: dict) -> dict:
    win = window(start, seconds)
    return make_record(
        "Incident",
        store=STORE,
        device=camera,
        source_kind=SOURCE_KIND,
        id=id,
        subject=id,
        time=win["end"],
        model=model,
        data={
            "incidentType": incident_type,
            "status": "open",  # only a person moves an Incident past open
            "confidence": confidence,
            "window": win,
            "location": {"zone": ZONE, "camera": camera},
            "summary": summary[:500],
            "evidence": [evidence_id],
        },
    )
