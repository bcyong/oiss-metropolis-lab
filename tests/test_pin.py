import subprocess
from pathlib import Path

from lab.oiss.pin import OISS_REF

ROOT = Path(__file__).resolve().parents[1]


def test_pin_matches_the_submodule():
    head = subprocess.run(
        ["git", "-C", str(ROOT / "vendor" / "oiss"), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == OISS_REF, "vendor/oiss moved; update OISS_REF in lab/oiss/pin.py"
