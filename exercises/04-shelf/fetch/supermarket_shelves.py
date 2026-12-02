"""Put the Supermarket Shelves photos in place for exercise 4.

    uv run python exercises/04-shelf/fetch/supermarket_shelves.py                    # how to get it
    uv run python exercises/04-shelf/fetch/supermarket_shelves.py --from ~/Downloads/<the download>

Source: Humans in the Loop, https://humansintheloop.org/resources/datasets/supermarket-shelves-dataset/
License: CC0 1.0 (public domain), open for academic and commercial use, per that page.
45 shelf photos with 11,743 boxes in two classes, Product and Price.

The publisher hands the dataset out through a short form on that page, so the download is
yours to do in a browser. This script doesn't fill or submit the form. Point --from at
what you downloaded (a .zip or an unpacked folder) and it copies it to
data/supermarket-shelves/, which git ignores, and checks that the photos and their boxes
read.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shelf.dataset import label_folders, load_shelves  # noqa: E402

PAGE = "https://humansintheloop.org/resources/datasets/supermarket-shelves-dataset/"


def _safe_extract(archive: Path, dest: Path) -> None:
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise SystemExit(f"{archive} has a file outside its folder: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
        # Archives often hold more archives; open one level of them.
        for inner in sorted(dest.rglob("*.zip")):
            _safe_extract(inner, inner.with_suffix(""))
            inner.unlink()


def _has_labels(folder: Path) -> bool:
    return any(p.suffix.lower() in {".json", ".xml"} for p in folder.rglob("*"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="source", type=Path, help="the .zip or folder you downloaded")
    p.add_argument("--dest", type=Path, default=ROOT / "data" / "supermarket-shelves")
    args = p.parse_args()

    if args.source is None:
        if args.dest.is_dir():
            summarize(args.dest)
            return
        print(f"Open {PAGE} in your browser, fill in its form, and download the dataset (CC0 1.0).")
        print("Then run: uv run python exercises/04-shelf/fetch/supermarket_shelves.py --from <the .zip or folder>")
        raise SystemExit(1)

    src = args.source.expanduser()
    if not src.exists():
        raise SystemExit(f"{src} not found")
    if src.is_dir() and not _has_labels(src) and _has_labels(src.parent):
        print(f"{src} holds no labels; taking the folder above it, which does: {src.parent}")
        src = src.parent
    args.dest.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, args.dest, dirs_exist_ok=True)
    else:
        _safe_extract(src, args.dest)

    summarize(args.dest)


def summarize(dest: Path) -> None:
    """Count the photos and labels in dest and compare them with the publisher's page."""
    photos = load_shelves(dest)
    boxes = sum(len(ph.products) + len(ph.prices) for ph in photos)
    dropped: dict[str, int] = {}
    for ph in photos:
        for reason, n in ph.dropped.items():
            dropped[reason] = dropped.get(reason, 0) + n
    print(f"{len(photos)} photos, {boxes} boxes in {dest}")
    if dropped:
        print(f"{sum(dropped.values())} labels not used as boxes: " + ", ".join(f"{n} {r}" for r, n in sorted(dropped.items())))
    folders = label_folders(dest)
    if len(folders) > 1:
        print("Labels are in more than one folder; each photo is read once, from the first:")
        for folder, n in sorted(folders.items()):
            print(f"  {folder.relative_to(dest)}: {n} label files")
    labels = boxes + sum(dropped.values())
    if len(photos) == 45 and labels == 11743:
        print("That's all 45 photos and 11,743 labels the publisher's page lists.")
    else:
        print(f"The publisher's page lists 45 photos and 11,743 labels; this has {len(photos)} and {labels}.")


if __name__ == "__main__":
    main()
