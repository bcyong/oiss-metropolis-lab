"""Fetch part of RetailAction's test split (Standard AI) from Hugging Face.

    uv run python exercises/05-lp-verify/fetch/retailaction.py --accept-license          # first 400 test clips
    uv run python exercises/05-lp-verify/fetch/retailaction.py --accept-license --limit 2501

  Dataset  standard-cognition/RetailAction, data/test.tar (2,501 clips; the whole repo is 31.9 GB)
  License  Standard.AI Dataset License Agreement (Sep 24, 2025), in the repo's LICENSE file.
           Use, copies and derived work are allowed. Anything you share that uses it must name
           Standard Cognition as the author, carry a copy of the license and keep the NOTICE text.
           Keep people deidentified and never try to reidentify anyone. Commercial use past
           $10,000 in revenue needs Standard's own license. The license says that using the
           data binds you to it, so read it first:
           https://huggingface.co/datasets/standard-cognition/RetailAction/blob/main/LICENSE

The tar is streamed and only the first --limit samples are kept, so you don't need the whole
test split on disk. Each sample lands in data/retailaction/test/sample_xxxxx/ with
rank0_video.mp4, rank1_video.mp4 and metadata.json. A NOTICE file is written next to them.
Set HF_TOKEN if Hugging Face asks you to sign in.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

from lab.net import urlopen  # certifi's root certificates, so uv's Python on a Mac can verify HTTPS

ROOT = Path(__file__).resolve().parents[3]  # the repo: data/, models/ and out/ are shared
sys.path.insert(0, str(ROOT / "exercises" / "05-lp-verify"))  # for lp_verify

from lp_verify.retailaction import NOTICE  # noqa: E402

DEST = ROOT / "data" / "retailaction"
BASE = "https://huggingface.co/datasets/standard-cognition/RetailAction/resolve/main"
KEEP = {"rank0_video.mp4", "rank1_video.mp4", "metadata.json"}
SAMPLE = re.compile(r"^[A-Za-z0-9_.-]+$")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--accept-license", action="store_true", help="you've read Standard AI's license and accept it")
    p.add_argument("--split", default="test", choices=["test", "validation", "train"])
    p.add_argument("--limit", type=int, default=400)
    args = p.parse_args()
    if not args.accept_license:
        print(__doc__)
        print("Pass --accept-license once you've read and accepted Standard AI's license.", file=sys.stderr)
        return 2

    dest = DEST / args.split
    dest.mkdir(parents=True, exist_ok=True)
    (DEST / "NOTICE").write_text(NOTICE + "\nAuthor: Standard Cognition. License: " + BASE.replace("/resolve/main", "/blob/main/LICENSE") + "\n")
    url = f"{BASE}/data/{args.split}.tar"
    print(f"GET {url} (streaming, keeping {args.limit} samples)")
    req = urllib.request.Request(url)
    if os.environ.get("HF_TOKEN"):
        req.add_header("authorization", f"Bearer {os.environ['HF_TOKEN']}")
    kept: set[str] = set()
    with urlopen(req) as r, tarfile.open(fileobj=r, mode="r|*") as tf:
        for m in tf:
            parts = m.name.replace("\\", "/").split("/")
            if not m.isfile() or len(parts) < 2 or parts[-1] not in KEEP or not SAMPLE.match(parts[-2]):
                continue
            sid = parts[-2]
            if sid not in kept and len(kept) >= args.limit:
                break
            kept.add(sid)
            (dest / sid).mkdir(exist_ok=True)
            src = tf.extractfile(m)
            if src is not None:
                (dest / sid / parts[-1]).write_bytes(src.read())
            if len(kept) % 100 == 0 and parts[-1] == "metadata.json":
                print(f"  {len(kept)} samples")
    complete = sum(all((dest / s / k).exists() for k in KEEP) for s in kept)
    print(f"{complete} complete samples in {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
