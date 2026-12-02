"""Fetch one scene of NVIDIA PhysicalAI-SmartSpaces (the 2024 multi-camera tracking set).

    uv run python exercises/06-search/fetch/smartspaces.py                          # scene_072, 2 cameras
    uv run python exercises/06-search/fetch/smartspaces.py --scene scene_073 --cameras 4
    uv run python exercises/06-search/fetch/smartspaces.py --list                   # scenes and camera counts

Source: https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces
License: CC BY 4.0. Credit NVIDIA when you show its frames. No sign-in is needed.

The 2024 set is about 217 GB, so this takes one scene and a few of its cameras: each camera is
one MP4 of about 13 minutes at 1080p and 30 fps, about 250 MB. The dataset card says scenes 071
to 080 are a retail space with a storage room; camera_0649 in scene_071 is corrupted, so the
default is scene_072. The scene's calibration and ground-truth files come too. Downloads go to
data/smartspaces/ in the dataset's own layout, and git ignores data/.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = "nvidia/PhysicalAI-SmartSpaces"
ROOT = Path(__file__).resolve().parents[3]
PREFIX = "MTMC_Tracking_2024/"


def scene_files(api: HfApi) -> dict[str, list[str]]:
    files = defaultdict(list)
    for f in api.list_repo_files(REPO, repo_type="dataset"):
        m = re.match(rf"{PREFIX}[^/]+/(scene_\d+)/", f)
        if m:
            files[m.group(1)].append(f)
    return files


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default="scene_072")
    p.add_argument("--cameras", default="2", help="how many cameras, or camera folder names separated by commas")
    p.add_argument("--list", action="store_true", help="list the 2024 scenes and their cameras, and stop")
    p.add_argument("--dest", type=Path, default=ROOT / "data" / "smartspaces")
    a = p.parse_args()

    files = scene_files(HfApi())
    if a.list:
        for scene, fs in sorted(files.items()):
            cams = sorted({f.split("/")[3] for f in fs if f.endswith("/video.mp4")})
            print(f"{scene}: {len(cams)} cameras ({fs[0].split('/')[1]})")
        return
    if a.scene not in files:
        raise SystemExit(f"{a.scene} is not in {PREFIX} of {REPO}. Use --list to see the scenes.")

    fs = files[a.scene]
    cams = sorted({f.split("/")[3] for f in fs if f.endswith("/video.mp4")})
    chosen = cams[: int(a.cameras)] if a.cameras.isdigit() else [c.strip() for c in a.cameras.split(",")]
    missing = sorted(set(chosen) - set(cams))
    if missing:
        raise SystemExit(f"{a.scene} has no {', '.join(missing)}. Its cameras: {', '.join(cams)}")
    wanted = [f for f in fs if not f.endswith(".mp4")] + [f for f in fs if f.endswith("/video.mp4") and f.split("/")[3] in chosen]
    print(f"{REPO} {a.scene}: {', '.join(chosen)} of {len(cams)} cameras -> {a.dest} (CC BY 4.0)")
    snapshot_download(REPO, repo_type="dataset", allow_patterns=wanted, local_dir=a.dest)
    size = sum(f.stat().st_size for f in a.dest.rglob("*") if f.is_file())
    print(f"done: {size / 1e6:.0f} MB in {a.dest}")


if __name__ == "__main__":
    main()
