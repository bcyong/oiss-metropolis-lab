"""Fetch Perceive multiview retail tracking testcases and their calibration.

    uv run python scripts/fetch/perceive.py                     # 006 and 007 (site03)
    uv run python scripts/fetch/perceive.py 011_site06_standing

Source: https://huggingface.co/datasets/prcvlabs/multiview-retail-tracking
License: CC BY-NC 4.0 (non-commercial research and education). The dataset asks users
not to try to identify any person or location shown. Code: github.com/prcvlabs/multiview
(Apache 2.0). No sign-in is needed.

Downloads go to data/perceive/ in the dataset's own layout, and git ignores data/. Only
the named testcases are fetched, plus the scene and stereo calibration files they use;
the 007 testcase alone is about 70 MB.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "prcvlabs/multiview-retail-tracking"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ["006_site03_tracks", "007_site03_sparse_tracks"]


def fetch(testcases: list[str], dest: Path) -> None:
    def get(patterns: list[str]) -> None:
        snapshot_download(REPO, repo_type="dataset", allow_patterns=patterns, local_dir=dest)

    print(f"{REPO} -> {dest} (CC BY-NC 4.0)")
    get([f"testcases/{t}/{f}" for t in testcases for f in ("manifest.json", "ground-truth.json")])

    calib = []
    for t in testcases:
        manifest = dest / "testcases" / t / "manifest.json"
        if not manifest.exists():
            raise SystemExit(f"{t} has no manifest.json on {REPO}. Check the name on the dataset page.")
        m = json.loads(manifest.read_text())
        calib.append(f"calibration/scenes/{m['scene-key']}*.json")
        calib += [f"calibration/binocular/{v['camera']}.json" for v in m["videos"]]
        has_truth = (dest / "testcases" / t / "ground-truth.json").exists()
        print(f"  {t}: scene {m['scene-key']}, {len(m['videos'])} cameras, ground truth {'yes' if has_truth else 'no'}")
    get(sorted(set(calib)))
    get([f"testcases/{t}/*.mp4" for t in testcases])

    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"done: {size / 1e6:.0f} MB in {dest}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("testcases", nargs="*", default=DEFAULT)
    p.add_argument("--dest", type=Path, default=ROOT / "data" / "perceive")
    args = p.parse_args()
    fetch(args.testcases, args.dest)


if __name__ == "__main__":
    main()
