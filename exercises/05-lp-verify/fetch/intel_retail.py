"""Fetch Intel's Video Summarization for Retail clips (180 MB) from Hugging Face.

    uv run python exercises/05-lp-verify/fetch/intel_retail.py

  Dataset  Intel/Video_Summarization_For_Retail, file VideoSumForRetailData.zip
  License  CC BY-SA 4.0 (credit Intel; share derived media under the same license)
  Note     The clips are NOT anonymized: the card says they hold personally identifiable
           information. lp_verify blurs faces before a clip is stored or sent to a model.
           Keep the raw clips on your own disk and don't publish their frames.

Unzips to data/intel-retail/VideoSumForRetailData/{clips/, clips_anno.json}, which git ignores.
Set HF_TOKEN if Hugging Face asks you to sign in.
"""

from __future__ import annotations

import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from lab.net import urlopen  # certifi's root certificates, so uv's Python on a Mac can verify HTTPS

ROOT = Path(__file__).resolve().parents[3]  # the repo: data/, models/ and out/ are shared
DEST = ROOT / "data" / "intel-retail"
URL = "https://huggingface.co/datasets/Intel/Video_Summarization_For_Retail/resolve/main/VideoSumForRetailData.zip"


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """Extract only plain files that land inside dest."""
    root = dest.resolve()
    for info in zf.infolist():
        target = (dest / info.filename).resolve()
        if info.is_dir() or not target.is_relative_to(root) or info.filename.startswith("__MACOSX"):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as out:
            shutil.copyfileobj(src, out)


def main() -> int:
    data = DEST / "VideoSumForRetailData"
    if (data / "clips_anno.json").exists():
        print(f"already in {data}")
        return 0
    DEST.mkdir(parents=True, exist_ok=True)
    archive = DEST / "VideoSumForRetailData.zip"
    if not archive.exists():
        print(f"GET {URL}")
        req = urllib.request.Request(URL)
        if os.environ.get("HF_TOKEN"):
            req.add_header("authorization", f"Bearer {os.environ['HF_TOKEN']}")
        with urlopen(req) as r, open(archive.with_suffix(".part"), "wb") as f:
            shutil.copyfileobj(r, f)
        archive.with_suffix(".part").rename(archive)
    with zipfile.ZipFile(archive) as zf:
        safe_extract(zf, DEST)
    nested = data / "VideoSumForRetailData"
    if nested.is_dir():  # Intel's own loader flattens one nested folder too
        for p in nested.iterdir():
            shutil.move(str(p), data / p.name)
        nested.rmdir()
    if not (data / "clips_anno.json").exists():
        found = sorted(DEST.rglob("clips_anno.json"))
        print(f"clips_anno.json is at {found[0]}" if found else "no clips_anno.json in the archive", file=sys.stderr)
    clips = list((data / "clips").glob("*")) if (data / "clips").is_dir() else []
    print(f"{len(clips)} clips in {data / 'clips'}")
    archive.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
