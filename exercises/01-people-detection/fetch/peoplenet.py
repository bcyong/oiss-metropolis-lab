"""Fetch NVIDIA PeopleNet and PeopleNet Transformer v2 from the NGC catalog.

    uv run python fetch/peoplenet.py                 # both
    uv run python fetch/peoplenet.py peoplenet

  peoplenet              nvidia/tao/peoplenet:deployable_quantized_onnx_v2.6.3
                         DetectNet_v2 on ResNet34, 960x544 RGB, person/bag/face
  peoplenet-transformer  nvidia/tao/peoplenet_transformer_v2:deployable_v1.0
                         DINO with a FAN-Small backbone, about 200 MB

License: NVIDIA Open Model License (see each model's NGC page). Models go to models/<key>/,
which git ignores, so they are never committed.

Uses the NGC CLI when it is installed and set up (`ngc config set`). Otherwise it tries
NGC's download endpoint without an API key; if NGC asks for one, the script says where
to download the version by hand.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "exercises" / "01-people-detection"))

from people_detection.models import SPECS  # noqa: E402


def urls(ngc: str, version: str) -> list[str]:
    org, team, name = ngc.split("/")
    return [
        f"https://api.ngc.nvidia.com/v2/models/org/{org}/team/{team}/{name}/{version}/zip",
        f"https://api.ngc.nvidia.com/v2/models/{org}/{team}/{name}/versions/{version}/zip",
    ]


def fetch(key: str) -> Path:
    spec = SPECS[key]
    dest = spec.folder
    dest.mkdir(parents=True, exist_ok=True)
    if list(dest.rglob("*.onnx")):
        print(f"{spec.name}: already in {dest}")
        return dest

    if shutil.which("ngc"):
        cmd = ["ngc", "registry", "model", "download-version", f"{spec.ngc}:{spec.version}", "--dest", str(dest)]
        print(" ".join(cmd))
        if subprocess.run(cmd).returncode == 0 and list(dest.rglob("*.onnx")):
            return dest
        print("NGC CLI download failed; trying the public endpoint")

    archive = dest / f"{spec.version}.zip"
    for url in urls(spec.ngc, spec.version):
        print(f"GET {url}")
        try:
            with urllib.request.urlopen(url) as r, open(archive, "wb") as f:
                shutil.copyfileobj(r, f)
            break
        except Exception as e:  # try the next URL form
            print(f"  {e}")
    else:
        raise SystemExit(
            f"Could not download {spec.ngc}:{spec.version}. Open https://catalog.ngc.nvidia.com/orgs/nvidia/teams/"
            f"tao/models/{spec.ngc.split('/')[-1]}, pick version {spec.version}, download it, and unzip it into {dest}."
        )
    with zipfile.ZipFile(archive) as z:
        z.extractall(dest)
    archive.unlink()
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", default=sorted(SPECS), choices=sorted(SPECS))
    args = p.parse_args()
    for key in args.models:
        dest = fetch(key)
        for f in sorted(dest.rglob("*")):
            if f.is_file():
                print(f"  {f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
