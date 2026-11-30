"""Check a PoseLift download (UNC Charlotte, WACV 2025): poses and labels, no video.

    uv run python exercises/05-lp-verify/fetch/poselift.py

  Dataset  https://github.com/TeCSAR-UNCC/PoseLift, files in a Google Drive folder linked
           from its README (about 153 .pkl pose files and .npy label files)
  License  Apache-2.0 per the repo's sidebar; its README asks commercial users to contact
           invent@charlotte.edu.

Google Drive folders don't download cleanly from a script, so get them in a browser: open
the Drive link in the repo's README, download the folder, and unzip it into data/poselift/
(any layout under it works; the lab finds every .pkl and the .npy with the same name). Then
run this script to check every file loads.

The poses come as Python pickles. A pickle can run code when it is loaded, so the lab never
uses pickle.load on them: lp_verify.safe_pickle rebuilds only plain data and NumPy arrays and
refuses anything else. This script runs that check on every file.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # the repo: data/, models/ and out/ are shared
sys.path.insert(0, str(ROOT / "exercises" / "05-lp-verify"))  # for lp_verify

from lp_verify import poselift  # noqa: E402
from lp_verify.safe_pickle import UnsafePickle  # noqa: E402

DEST = ROOT / "data" / "poselift"


def main() -> int:
    pairs = poselift.find_videos(DEST)
    if not pairs:
        print(__doc__)
        print(f"No .pkl files under {DEST} yet.", file=sys.stderr)
        return 1
    bad = 0
    for pkl, labels in pairs:
        try:
            v = poselift.load_video(pkl, labels)
        except (UnsafePickle, ValueError, OSError) as e:
            bad += 1
            print(f"  {pkl.relative_to(DEST)}: {e}")
            continue
        if labels is not None and v.labels is not None and v.labels.any():
            print(f"  {v.name}: {v.n_frames} frames, {len(v.tracks)} people, {int(v.labels.sum())} shoplifting frames")
    labeled = sum(1 for _, l in pairs if l)
    print(f"{len(pairs)} pose files, {labeled} label files, {bad} refused or unreadable, in {DEST}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
