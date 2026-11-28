"""Check records with the OISS validator from the pinned submodule."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from oiss_validate import Problem, Validator

from .pin import OISS_VERSION

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "vendor" / "oiss" / "schemas" / f"v{OISS_VERSION}"


class InvalidRecord(ValueError):
    """A record failed the OISS schemas or rules. problems lists why."""

    def __init__(self, record: Any, problems: Iterable[Problem]) -> None:
        self.record = record
        self.problems = list(problems)
        rid = record.get("id") if isinstance(record, dict) else None
        lines = "\n".join(f"  {p}" for p in self.problems)
        super().__init__(f"record {rid!r} is not valid OISS:\n{lines}")


@lru_cache(maxsize=1)
def validator() -> Validator:
    if not SCHEMA_DIR.is_dir():
        raise RuntimeError(
            f"OISS schemas not found at {SCHEMA_DIR}. Run `git submodule update --init` first."
        )
    return Validator(SCHEMA_DIR)


def check(record: dict[str, Any]) -> dict[str, Any]:
    """Return the record if it is valid OISS, or raise InvalidRecord."""
    problems = validator().problems(record)
    if problems:
        raise InvalidRecord(record, problems)
    return record
