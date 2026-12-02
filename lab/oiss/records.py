"""Build OISS record envelopes for lab output.

Every record the lab writes goes through make_record, so the envelope is filled the same
way everywhere: CloudEvents fields, the OISS extensions, a dataschema pinned to the OISS
commit in vendor/oiss, and provenance with the source kind and marked synthetic.

Lab records are always marked synthetic, even when they come from real footage, because
the OISS identifiers spec requires it for demo and test data, and the lab's stores and
items are made up.
"""

from __future__ import annotations

import copy
import re
from datetime import datetime
from typing import Any, Mapping

from .pin import OISS_VERSION, SCHEMA_BASE

LAB_SYSTEM = "oiss-metropolis-lab"

# Record type -> (schema file, privacy class the lab uses unless told otherwise).
# The default is the least sensitive class OISS allows for the type.
RECORD_TYPES: dict[str, tuple[str, str]] = {
    "StoreLayout": ("store-layout.schema.json", "operational"),
    "ShelfObservation": ("shelf-observation.schema.json", "operational"),
    "ZoneMetric": ("zone-metric.schema.json", "aggregate"),
    "ShopperPath": ("shopper-path.schema.json", "anonymous_path"),
    "Incident": ("incident.schema.json", "restricted"),
    "Evidence": ("evidence.schema.json", "restricted"),
    "Task": ("task.schema.json", "operational"),
}

# OISS 0.3's provenance.sourceKind vocabulary: what kind of source sent a record, so a
# consumer can tell sources apart without knowing their names. The vocabulary is open, but
# the lab only writes kinds OISS names, so a typo fails here rather than reading as "other".
SOURCE_KINDS = (
    "shelf_robot", "shelf_camera", "shelf_label", "associate_audit", "people_counting",
    "shopper_tracking", "loss_prevention", "vision_model", "task_management", "space_planning",
    "item_master", "price_file", "point_of_sale", "inventory", "store_operations",
    "integration", "other",
)

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def source_for(store: str, device: str) -> str:
    """The CloudEvents source for a lab device in a store, such as urn:oiss:lab-shelves:lab:shelf-cam-01."""
    for label, value in (("store", store), ("device", device)):
        if not _ID.match(value):
            raise ValueError(f"{label} {value!r} must be an OISS id (letters, digits and . _ : -)")
    return f"urn:oiss:{store}:lab:{device}"


def _timestamp(value: datetime | str) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("record times need a UTC offset; got a naive datetime")
        return value.isoformat()
    return value


def make_record(
    rtype: str,
    *,
    store: str,
    device: str,
    id: str,
    subject: str,
    time: datetime | str,
    data: Mapping[str, Any],
    source_kind: str,
    privacy: str | None = None,
    model: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return one OISS record. rtype is the short type name, such as "ZoneMetric".

    data is the record's data object without provenance; make_record adds provenance with
    system oiss-metropolis-lab, source_kind as its sourceKind, the model if given, and
    synthetic: true. A provenance already in data is kept, but sourceKind is set from
    source_kind and synthetic is still forced to true. OISS 0.3 asks producers to send a
    sourceKind on every record, so it is required here.
    """
    if rtype not in RECORD_TYPES:
        raise ValueError(f"unknown OISS record type {rtype!r}; expected one of {', '.join(RECORD_TYPES)}")
    schema_file, default_privacy = RECORD_TYPES[rtype]
    if source_kind not in SOURCE_KINDS:
        raise ValueError(f"unknown OISS source kind {source_kind!r}; expected one of {', '.join(SOURCE_KINDS)}")

    body = copy.deepcopy(dict(data))
    provenance = dict(body.get("provenance") or {"system": LAB_SYSTEM})
    provenance.setdefault("system", LAB_SYSTEM)
    provenance["sourceKind"] = source_kind
    if model is not None:
        provenance["model"] = dict(model)
    provenance["synthetic"] = True
    body["provenance"] = provenance

    return {
        "specversion": "1.0",
        "id": id,
        "source": source_for(store, device),
        "type": f"oiss.{rtype}",
        "time": _timestamp(time),
        "subject": subject,
        "dataschema": f"{SCHEMA_BASE}/{schema_file}",
        "datacontenttype": "application/json",
        "oissversion": OISS_VERSION,
        "oissstore": store,
        "oissprivacy": privacy or default_privacy,
        "data": body,
    }
