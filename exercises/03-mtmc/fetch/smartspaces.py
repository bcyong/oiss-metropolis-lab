"""Fetch one scene of NVIDIA PhysicalAI-SmartSpaces (2024 subset) for exercise 3.

    uv run python exercises/03-mtmc/fetch/smartspaces.py --list                 # scenes with ground truth
    uv run python exercises/03-mtmc/fetch/smartspaces.py --list scene_041       # one scene's cameras and sizes
    uv run python exercises/03-mtmc/fetch/smartspaces.py                        # scene_041, its first 4 cameras
    uv run python exercises/03-mtmc/fetch/smartspaces.py scene_012 --cameras 4  # another scene
    uv run python exercises/03-mtmc/fetch/smartspaces.py scene_041 --camera-ids 264 265 --eval

Source: https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces (MTMC_Tracking_2024)
License: CC BY 4.0. Credit NVIDIA and the AI City Challenge 2024 (Wang et al., "The 8th
AI City Challenge", CVPR Workshops 2024) wherever you show the footage. The people and
spaces are rendered with NVIDIA Omniverse; no real person is shown.

The 2024 set is about 217 GB, so this takes one scene: its ground_truth.txt and, for the
cameras you pick, video.mp4 (about 200 MB each) and calibration.json. Train scenes
(001-040) and validation scenes (041-060) have ground truth; test scenes don't. --eval
also takes the challenge's evaluation script. Files go to data/smartspaces/ in the
dataset's own layout, and git ignores data/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = "nvidia/PhysicalAI-SmartSpaces"
BASE = "MTMC_Tracking_2024"
SPLITS = ("train", "val")
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENE = "scene_041"


def _tree(api: HfApi, path: str) -> list:
    return list(api.list_repo_tree(REPO, path_in_repo=path, repo_type="dataset"))


def find(api: HfApi, scene: str) -> tuple[str, list]:
    """The split a scene is in, and its folder listing."""
    for split in SPLITS:
        try:
            return split, _tree(api, f"{BASE}/{split}/{scene}")
        except Exception:  # not in this split
            continue
    raise SystemExit(f"{scene} is not in {BASE}/train or {BASE}/val on {REPO}. Run with --list to see the scenes.")


def cameras_in(api: HfApi, split: str, scene: str, listing: list) -> list[tuple[str, int]]:
    """Camera folder names with the size of each video, in bytes."""
    out = []
    for item in listing:
        name = item.path.rsplit("/", 1)[-1]
        if name.startswith("camera_"):
            size = sum(getattr(f, "size", 0) or 0 for f in _tree(api, item.path))
            out.append((name, size))
    return sorted(out)


def list_scenes(api: HfApi, scene: str | None) -> None:
    if scene:
        split, listing = find(api, scene)
        print(f"{split}/{scene}:")
        for item in listing:
            if getattr(item, "size", None):
                print(f"  {item.path.rsplit('/', 1)[-1]}  {item.size / 1e6:.1f} MB")
        for name, size in cameras_in(api, split, scene, listing):
            print(f"  {name}/  {size / 1e6:.0f} MB")
        return
    for split in SPLITS:
        names = sorted(i.path.rsplit("/", 1)[-1] for i in _tree(api, f"{BASE}/{split}") if "scene_" in i.path)
        print(f"{split}: {' '.join(names)}")


def fetch(api: HfApi, scene: str, count: int, ids: list[int] | None, dest: Path, with_eval: bool) -> None:
    split, listing = find(api, scene)
    cams = [name for name, _ in cameras_in(api, split, scene, listing)]
    if ids:
        wanted = [f"camera_{i:04d}" for i in ids]
        missing = sorted(set(wanted) - set(cams))
        if missing:
            raise SystemExit(f"{scene} has no {', '.join(missing)}. Its cameras: {', '.join(cams)}")
        cams = wanted
    else:
        cams = cams[:count]
    folder = f"{BASE}/{split}/{scene}"
    patterns = [f"{folder}/ground_truth.txt"]
    patterns += [f"{folder}/{c}/calibration.json" for c in cams] + [f"{folder}/{c}/video.mp4" for c in cams]
    if with_eval:
        patterns.append(f"{BASE}/eval/**")
    print(f"{REPO} {folder} -> {dest} (CC BY 4.0)")
    print(f"  cameras: {', '.join(cams)}")
    snapshot_download(REPO, repo_type="dataset", allow_patterns=patterns, local_dir=dest)
    scene_dir = dest / folder
    size = sum(f.stat().st_size for f in scene_dir.rglob("*") if f.is_file())
    print(f"done: {size / 1e6:.0f} MB in {scene_dir}")
    print(f"next: uv run python -m mtmc scene {scene} --preview out/mtmc/{scene}/cameras.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", nargs="?", default=None)
    p.add_argument("--list", action="store_true", help="list scenes, or one scene's cameras, and stop")
    p.add_argument("--cameras", type=int, default=4, help="how many cameras to take, in folder order")
    p.add_argument("--camera-ids", type=int, nargs="*", help="take these cameras instead, such as 264 265")
    p.add_argument("--eval", action="store_true", help="also take the challenge's evaluation script")
    p.add_argument("--dest", type=Path, default=ROOT / "data" / "smartspaces")
    args = p.parse_args()
    api = HfApi()
    if args.list:
        list_scenes(api, args.scene)
        return
    fetch(api, args.scene or DEFAULT_SCENE, args.cameras, args.camera_ids, args.dest, args.eval)


if __name__ == "__main__":
    sys.exit(main())
