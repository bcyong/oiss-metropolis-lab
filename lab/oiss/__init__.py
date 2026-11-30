"""The lab's one way to write OISS: build records, check them, write store days.

    from lab.oiss import Day, make_record

    layout = make_record("StoreLayout", store="lab-shelves", device="layout", ...)
    day = Day(layout, "2026-11-17")
    day.add(make_record("ZoneMetric", store="lab-shelves", device="cam-01", ...))
    day.write("out")
"""

from .day import Day
from .pin import OISS_REF, OISS_TAG, OISS_VERSION
from .records import LAB_SYSTEM, RECORD_TYPES, make_record, source_for
from .validate import InvalidRecord, check

__all__ = [
    "Day",
    "InvalidRecord",
    "LAB_SYSTEM",
    "OISS_REF",
    "OISS_TAG",
    "OISS_VERSION",
    "RECORD_TYPES",
    "check",
    "make_record",
    "source_for",
]
