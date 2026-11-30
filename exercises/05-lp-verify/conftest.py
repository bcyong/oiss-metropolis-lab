"""Puts this exercise's folder on the import path, so its tests import lp_verify and lp_fixture."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for path in (HERE, HERE / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
