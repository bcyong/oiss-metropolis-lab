"""Fetch NVIDIA ReIdentificationNet from the NGC catalog for exercise 3.

    uv run python exercises/03-mtmc/fetch/reidentificationnet.py

  nvidia/tao/reidentificationnet:deployable_v1.2
  ResNet50, 256x128 RGB person crops in, an appearance embedding out

License: NVIDIA Open Model License (see the model's NGC page). The model goes to
models/reidentificationnet/, which git ignores, so it is never committed.

Uses the NGC CLI when it is installed and set up (`ngc config set`). Otherwise it tries
NGC's download endpoint without an API key; if NGC asks for one, the script says where
to download the version by hand.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from lab.net import download
from mtmc.appearance import MODELS_DIR, REID_NGC, REID_VERSION

ROOT = Path(__file__).resolve().parents[3]

DEST = MODELS_DIR / "reidentificationnet"


def urls(ngc: str, version: str) -> list[str]:
    org, team, name = ngc.split("/")
    return [
        f"https://api.ngc.nvidia.com/v2/models/org/{org}/team/{team}/{name}/{version}/zip",
        f"https://api.ngc.nvidia.com/v2/models/{org}/{team}/{name}/versions/{version}/zip",
    ]


def fetch() -> Path:
    DEST.mkdir(parents=True, exist_ok=True)
    if list(DEST.rglob("*.onnx")):
        print(f"ReIdentificationNet: already in {DEST}")
        return DEST
    if shutil.which("ngc"):
        cmd = ["ngc", "registry", "model", "download-version", f"{REID_NGC}:{REID_VERSION}", "--dest", str(DEST)]
        print(" ".join(cmd))
        if subprocess.run(cmd).returncode == 0 and list(DEST.rglob("*.onnx")):
            return DEST
        print("NGC CLI download failed; trying the public endpoint")
    archive = DEST / f"{REID_VERSION}.zip"
    for url in urls(REID_NGC, REID_VERSION):
        print(f"GET {url}")
        try:
            download(url, archive)
        except Exception as e:  # try the next URL form
            print(f"  {e}")
            continue
        if zipfile.is_zipfile(archive):
            break
        print("  the reply wasn't a zip")
        archive.unlink()
    else:
        raise SystemExit(
            f"Could not download {REID_NGC}:{REID_VERSION}. Open https://catalog.ngc.nvidia.com/orgs/nvidia/teams/"
            f"tao/models/reidentificationnet, pick version {REID_VERSION}, download it, and unzip it into {DEST}."
        )
    with zipfile.ZipFile(archive) as z:
        z.extractall(DEST)
    archive.unlink()
    return DEST


def main() -> None:
    dest = fetch()
    for f in sorted(dest.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.1f} MB")
    print("next: uv run python -m mtmc inspect")


if __name__ == "__main__":
    main()
