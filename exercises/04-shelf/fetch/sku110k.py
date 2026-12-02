"""Fetch SKU-110K's test split for exercise 4's gap detection at scale.

    uv run python exercises/04-shelf/fetch/sku110k.py                       # stream the archive, keep the test split
    uv run python exercises/04-shelf/fetch/sku110k.py --from SKU110K_fixed.tar.gz

Source: Goldman et al., "Precise Detection in Densely Packed Scenes" (CVPR 2019),
github.com/eg4000/SKU110K_CVPR19. About 11,700 shelf photos with about 1.7 million product
boxes, one class. License: academic and non-commercial use only, per the project's README.
Keep its photos off any public page.

The archive is 13.6 GB and holds every split. This reads it as a stream and keeps only the
annotation CSVs and the test images (test_*.jpg, 2,936 of them), in data/sku110k/, which
git ignores. Nothing else is written to disk.
"""

from __future__ import annotations

import argparse
import re
import shutil
import tarfile
from pathlib import Path

from lab.net import urlopen

ROOT = Path(__file__).resolve().parents[3]
URLS = [
    "https://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz",
    "http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz",
]
KEEP = re.compile(r"(^|/)(annotations/annotations_(train|val|test)\.csv|images/test_\d+\.jpg)$")


def _extract(stream, dest: Path, split: str) -> int:
    keep = re.compile(KEEP.pattern.replace("test_", f"{split}_"))
    kept = 0
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for m in tar:
            match = keep.search(m.name)
            if not m.isfile() or not match:
                continue
            target = dest / match.group(2)  # annotations/... or images/<name>, never a path from the archive
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            kept += 1
            if kept % 250 == 0:
                print(f"  {kept} files kept")
    return kept


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="source", type=Path, help="an SKU110K_fixed.tar.gz you already have")
    p.add_argument("--split", choices=["test", "val", "train"], default="test")
    p.add_argument("--dest", type=Path, default=ROOT / "data" / "sku110k")
    args = p.parse_args()
    print("SKU-110K: optional. Its test photos are for `python -m shelf gaps`, which measures gap detection")
    print("at scale; the rest of exercise 4 doesn't need them. Academic and non-commercial use only.")

    if args.source:
        with open(args.source.expanduser(), "rb") as f:
            kept = _extract(f, args.dest, args.split)
    else:
        for url in URLS:
            print(f"GET {url} (13.6 GB, streamed)")
            try:
                with urlopen(url, timeout=60) as r:
                    kept = _extract(r, args.dest, args.split)
                break
            except OSError as e:
                print(f"  {e}")
        else:
            raise SystemExit(
                "Could not download SKU-110K. Download it with curl, which resumes if it stops, and rerun with --from:\n"
                f"  curl -L -C - -o ~/Downloads/SKU110K_fixed.tar.gz {URLS[0]}\n"
                "  uv run python exercises/04-shelf/fetch/sku110k.py --from ~/Downloads/SKU110K_fixed.tar.gz"
            )
    images = len(list((args.dest / "images").glob(f"{args.split}_*.jpg")))
    print(f"done: {kept} files kept, {images} {args.split} images in {args.dest}")


if __name__ == "__main__":
    main()
