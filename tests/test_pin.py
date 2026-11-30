import json
import subprocess
from pathlib import Path

from lab.oiss.pin import OISS_REF, OISS_TAG, OISS_VERSION

ROOT = Path(__file__).resolve().parents[1]


def test_pin_matches_the_submodule():
    head = subprocess.run(
        ["git", "-C", str(ROOT / "vendor" / "oiss"), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == OISS_REF, "vendor/oiss moved; update OISS_REF in lab/oiss/pin.py"


def test_pin_is_a_released_oiss_version():
    versions = json.loads((ROOT / "vendor" / "oiss" / "schemas" / "versions.json").read_text())["versions"]
    release = next((v for v in versions if v["version"] == OISS_VERSION), None)
    assert release, f"OISS {OISS_VERSION} isn't in the submodule's schemas/versions.json"
    assert release["tag"] == OISS_TAG
    assert (ROOT / "vendor" / "oiss" / "schemas" / f"v{OISS_VERSION}").is_dir()
