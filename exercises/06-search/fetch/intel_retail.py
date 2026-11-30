"""Fetch Intel's Video Summarization for Retail clips and their descriptions.

    uv run python exercises/06-search/fetch/intel_retail.py

Source: https://huggingface.co/datasets/Intel/Video_Summarization_For_Retail
License: CC BY-SA 4.0. Anything made from the clips, blurred Evidence clips included, carries
the same license and needs credit to Intel.

The clips are NOT anonymized: the dataset card says they contain personally identifiable
information. They stay in data/, which git ignores. Exercise 6 blurs every person in every
frame before it stores a clip or sends a frame to a hosted model, and refuses to run on them
without the people detector. The card also asks that the data not be used to categorize or
detect theft directly; exercise 6 only searches and summarizes.

One zip of about 180 MB, unpacked to data/intel-retail/VideoSumForRetailData/ (clips/ and
clips_anno.json). No sign-in is needed.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "Intel/Video_Summarization_For_Retail"
ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=ROOT / "data" / "intel-retail")
    a = p.parse_args()

    print(f"{REPO} -> {a.dest} (CC BY-SA 4.0, not anonymized)")
    archive = Path(hf_hub_download(REPO, "VideoSumForRetailData.zip", repo_type="dataset", local_dir=a.dest))
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():  # keep every path inside dest
            if member.startswith("/") or ".." in Path(member).parts:
                raise SystemExit(f"refusing to unpack {member}: it points outside {a.dest}")
        z.extractall(a.dest)
    annos = sorted(a.dest.rglob("clips_anno.json"))
    clips = [f for f in a.dest.rglob("*") if f.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")]
    print(f"done: {len(clips)} clips, annotations {annos[0] if annos else 'not found'}")
    print("Next: uv run python -m video_search inspect-intel")


if __name__ == "__main__":
    main()
