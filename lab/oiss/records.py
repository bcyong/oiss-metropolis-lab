"""Build OISS record envelopes for lab output.

Every record the lab writes goes through make_record, so the envelope is filled the same
way everywhere: CloudEvents fields, the OISS extensions, a dataschema pinned to the OISS
commit in vendor/oiss, and provenance marked synthetic.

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
    privacy: str | None = None,
    model: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return one OISS record. rtype is the short type name, such as "ZoneMetric".

    data is the record's data object without provenance; make_record adds provenance with
    system oiss-metropolis-lab, the model if given, and synthetic: true. A provenance
    already in data is kept, but synthetic is still forced to true.
    """
    if rtype not in RECORD_TYPES:
        raise ValueError(f"unknown OISS record type {rtype!r}; expected one of {', '.join(RECORD_TYPES)}")
    schema_file, default_privacy = RECORD_TYPES[rtype]

    body = copy.deepcopy(dict(data))
    provenance = dict(body.get("provenance") or {"system": LAB_SYSTEM})
    provenance.setdefault("system", LAB_SYSTEM)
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
