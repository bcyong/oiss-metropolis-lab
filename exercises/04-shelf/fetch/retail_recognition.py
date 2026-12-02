"""Fetch NVIDIA Retail Object Recognition from the NGC catalog for exercise 4.

    uv run python exercises/04-shelf/fetch/retail_recognition.py

  nvidia/tao/retail_object_recognition:deployable_v2.0
      The embedding model behind Metropolis Few-Shot Product Recognition: FAN-Base-Hybrid,
      224x224 RGB, shipped as a decrypted ONNX (version 1.0 is encrypted for TensorRT).

License: NVIDIA's model EULA, linked from the model's NGC page; read it there before you use
the model. The model goes to models/retail-object-recognition/, which git ignores.

Uses the NGC CLI when it is installed and set up (`ngc config set`). Otherwise it tries
NGC's download endpoint without an API key; if NGC asks for one, the script says where to
download the version by hand.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from lab.net import download

ROOT = Path(__file__).resolve().parents[3]
NGC = "nvidia/tao/retail_object_recognition"
VERSION = "deployable_v2.0"
DEST = ROOT / "models" / "retail-object-recognition"


def urls() -> list[str]:
    org, team, name = NGC.split("/")
    return [
        f"https://api.ngc.nvidia.com/v2/models/org/{org}/team/{team}/{name}/{VERSION}/zip",
        f"https://api.ngc.nvidia.com/v2/models/{org}/{team}/{name}/versions/{VERSION}/zip",
    ]


def main() -> None:
    print("Retail Object Recognition: optional. It matches each product on the shelf to its facing's item")
    print("(`run --embedder retail-recognition`); without it, matching uses a color and shape signature.")
    DEST.mkdir(parents=True, exist_ok=True)
    if not list(DEST.rglob("*.onnx")):
        done = False
        if shutil.which("ngc"):
            cmd = ["ngc", "registry", "model", "download-version", f"{NGC}:{VERSION}", "--dest", str(DEST)]
            print(" ".join(cmd))
            done = subprocess.run(cmd).returncode == 0 and bool(list(DEST.rglob("*.onnx")))
        if not done:
            archive = DEST / f"{VERSION}.zip"
            for url in urls():
                print(f"GET {url}")
                try:
                    download(url, archive, timeout=300)
                    if not zipfile.is_zipfile(archive):
                        archive.unlink()
                        raise ValueError("the reply wasn't a zip")
                    break
                except Exception as e:  # try the next URL form
                    print(f"  {e}")
            else:
                raise SystemExit(
                    f"Could not download {NGC}:{VERSION}. Open https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/"
                    f"retail_object_recognition, pick version {VERSION}, download it, and unzip it into {DEST}."
                )
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    target = (DEST / info.filename).resolve()
                    if str(target).startswith(str(DEST.resolve())) and not info.is_dir():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(info) as src, open(target, "wb") as out:
                            shutil.copyfileobj(src, out)
            archive.unlink()
    for f in sorted(DEST.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.1f} MB")
    print("Check it with: uv run python -m shelf inspect")


if __name__ == "__main__":
    main()
