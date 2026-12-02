"""Read shelf photos and their labeled boxes from the two public datasets.

Supermarket Shelves (Humans in the Loop, CC0 1.0): 45 photos, boxes in two classes,
Product and Price. The publisher's page doesn't say which annotation format the download
uses, so the reader takes the three a labeling export usually comes in and works out which
one it has:
  - Supervisely: a JSON per photo (<photo>.json, under ann/ or annotations/), objects
    with classTitle and points.exterior (Humans in the Loop's free datasets usually ship
    this way)
  - COCO: one JSON file with images, annotations and categories
  - Pascal VOC: one XML file per photo
Classes are matched loosely: anything named like "price" is a price tag, anything else a
product.

SKU-110K (Goldman et al., CVPR 2019; academic and non-commercial use only): dense shelf
photos with product boxes in annotations/annotations_<split>.csv, no header, columns
image, x1, y1, x2, y2, class, image_width, image_height.
"""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .boxes import PRICE, PRODUCT, Box

IMAGE_EXT = {".jpg", ".jpeg", ".png"}


@dataclass
class ShelfPhoto:
    name: str  # file stem, unique within the dataset
    path: Path
    width: int
    height: int
    products: list[Box] = field(default_factory=list)
    prices: list[Box] = field(default_factory=list)
    labels: Path | None = None  # the annotation file the boxes came from
    dropped: dict[str, int] = field(default_factory=dict)  # labels not kept as boxes, by reason

    def image(self) -> np.ndarray:
        img = cv2.imread(str(self.path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"can't read {self.path}")
        return img


def _label(name: str) -> str:
    return PRICE if "price" in name.lower() or "tag" in name.lower() else PRODUCT


def _add(photo: ShelfPhoto, label: str, x1: float, y1: float, x2: float, y2: float) -> None:
    b = Box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), label).clip(photo.width, photo.height)
    if b.area > 0:
        (photo.prices if label == PRICE else photo.products).append(b)
    else:
        _drop(photo, "no area inside the photo")


def _drop(photo: ShelfPhoto, reason: str) -> None:
    photo.dropped[reason] = photo.dropped.get(reason, 0) + 1


def _images(root: Path) -> dict[str, Path]:
    found = {}
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in IMAGE_EXT and "edited" not in p.parts:
            found.setdefault(p.name, p)
    return found


def _supervisely_files(root: Path, images: dict[str, Path]) -> list[tuple[str, Path, dict]]:
    """(image name, file, contents) for each per-photo JSON with size and objects, named
    after its photo (001.jpg.json, or 001.json), in any folder: ann/ in a Supervisely
    export, annotations/ in other downloads."""
    stems = {Path(n).stem: n for n in images}
    found = []
    for ann in sorted(root.rglob("*.json")):
        if ann.name.startswith("._"):
            continue  # macOS resource forks copied off a zip
        base = ann.name[: -len(".json")]
        image_name = base if base in images else stems.get(base)
        if image_name is None:
            continue
        try:
            a = json.loads(ann.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(a, dict) and "objects" in a and "size" in a:
            found.append((image_name, ann, a))
    return found


def label_folders(root: Path | str) -> dict[Path, int]:
    """Each folder under root holding per-photo label files, with how many it holds."""
    root = Path(root)
    counts: dict[Path, int] = {}
    for _, ann, _ in _supervisely_files(root, _images(root)):
        counts[ann.parent] = counts.get(ann.parent, 0) + 1
    return counts


def _supervisely(root: Path, images: dict[str, Path]) -> list[ShelfPhoto]:
    """One photo per image name: a download with the labels in more than one folder (a
    copy, or an export beside the original) gives each photo once, from the first folder
    in name order."""
    photos: dict[str, ShelfPhoto] = {}
    for image_name, ann, a in _supervisely_files(root, images):
        name = Path(image_name).stem
        if name in photos:
            continue
        photo = ShelfPhoto(name, images[image_name], a["size"]["width"], a["size"]["height"], labels=ann)
        for obj in a.get("objects", []):
            pts = obj.get("points", {}).get("exterior") or []
            if len(pts) < 2:
                _drop(photo, "fewer than two points")
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            _add(photo, _label(obj.get("classTitle", "")), min(xs), min(ys), max(xs), max(ys))
        photos[name] = photo
    return list(photos.values())


def _coco(path: Path, images: dict[str, Path]) -> list[ShelfPhoto]:
    c = json.loads(path.read_text())
    cats = {cat["id"]: _label(cat["name"]) for cat in c["categories"]}
    by_id = {}
    for im in c["images"]:
        name = Path(im["file_name"]).name
        if name in images:
            by_id[im["id"]] = ShelfPhoto(Path(name).stem, images[name], im["width"], im["height"])
    for a in c["annotations"]:
        photo = by_id.get(a["image_id"])
        if photo is not None:
            x, y, w, h = a["bbox"]
            _add(photo, cats.get(a["category_id"], PRODUCT), x, y, x + w, y + h)
    return list(by_id.values())


def _voc(xmls: list[Path], images: dict[str, Path]) -> list[ShelfPhoto]:
    photos = []
    for x in xmls:
        r = ET.parse(x).getroot()
        name = Path(r.findtext("filename") or x.with_suffix(".jpg").name).name
        if name not in images:
            continue
        photo = ShelfPhoto(Path(name).stem, images[name], int(r.findtext("size/width")), int(r.findtext("size/height")))
        for obj in r.iter("object"):
            bb = obj.find("bndbox")
            vals = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            _add(photo, _label(obj.findtext("name") or ""), *vals)
        photos.append(photo)
    return photos


def load_shelves(root: Path | str) -> list[ShelfPhoto]:
    """Every labeled photo under root, in name order. Raises FileNotFoundError if none."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} not found. See exercises/04-shelf/README.md for how to get Supermarket Shelves.")
    images = _images(root)
    photos = _supervisely(root, images)
    if not photos:
        for j in sorted(root.rglob("*.json")):
            try:
                head = json.loads(j.read_text())
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(head, dict) and {"images", "annotations", "categories"} <= head.keys():
                photos = _coco(j, images)
                break
    if not photos:
        photos = _voc(sorted(root.rglob("*.xml")), images)
    if not photos:
        raise FileNotFoundError(
            f"no labeled photos under {root}: found {len(images)} images but no Supervisely, COCO or Pascal VOC"
            " annotations for them. The labels sit beside the images in the download (an annotations or ann"
            " folder), so point at the folder that holds both."
        )
    return sorted(photos, key=lambda p: p.name)


def load_sku110k(root: Path | str, split: str = "test", limit: int | None = None) -> list[ShelfPhoto]:
    """SKU-110K photos of one split with their product boxes, in the CSV's order."""
    root = Path(root)
    csv_path = root / "annotations" / f"annotations_{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found. Run exercises/04-shelf/fetch/sku110k.py first.")
    photos: dict[str, ShelfPhoto] = {}
    order: list[str] = []
    rows = defaultdict(list)
    with csv_path.open(newline="") as f:
        for row in csv.reader(f):
            if len(row) < 8 or not row[1].strip().lstrip("-").replace(".", "").isdigit():
                continue  # a header row, if the file has one
            name = row[0]
            if name not in photos:
                if limit is not None and len(order) >= limit:
                    continue
                photos[name] = ShelfPhoto(Path(name).stem, root / "images" / name, int(float(row[6])), int(float(row[7])))
                order.append(name)
            rows[name].append(row)
    for name in order:
        for r in rows[name]:
            _add(photos[name], PRODUCT, *(float(v) for v in r[1:5]))
    return [photos[n] for n in order]
