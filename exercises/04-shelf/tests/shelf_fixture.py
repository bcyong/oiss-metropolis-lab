"""A tiny shelf photo for tests, drawn in code, with labels in each annotation format.

Never exercise data: the exercise runs on Supermarket Shelves and SKU-110K. This only lets
CI check the planogram and compliance logic without a download.

Two shelves of four facings, each tag at the left of its facing, products 28 px wide:
  top shelf (level 1):    red x5, green x5, blue x1 (low), nothing (out of stock)
  bottom shelf (level 0): yellow x5, cyan x5, magenta x3, orange x5
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

W, H = 600, 400
TAG_X = [10, 160, 310, 460]
ROWS = {
    # level: (product top, product bottom, tag top, [(BGR color, units) per facing])
    1: (40, 170, 180, [((40, 40, 220), 5), ((60, 190, 60), 5), ((220, 80, 40), 1), (None, 0)]),
    0: (210, 360, 370, [((40, 220, 230), 5), ((220, 210, 40), 5), ((200, 60, 200), 3), ((30, 130, 250), 5)]),
}


def boxes() -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    products, prices = [], []
    for level, (top, bottom, tag_top, facings) in ROWS.items():
        for i, (color, units) in enumerate(facings):
            x0 = TAG_X[i]
            prices.append((x0, tag_top, x0 + 40, tag_top + 15))
            for k in range(units):
                products.append((x0 + 1 + 30 * k, top, x0 + 29 + 30 * k, bottom))
    return products, prices


def image() -> np.ndarray:
    img = np.full((H, W, 3), 170, np.uint8)
    for level, (top, bottom, tag_top, facings) in ROWS.items():
        cv2.rectangle(img, (0, tag_top - 6), (W, tag_top + 20), (110, 110, 110), -1)
        for i, (color, units) in enumerate(facings):
            x0 = TAG_X[i]
            cv2.rectangle(img, (x0, tag_top), (x0 + 40, tag_top + 15), (250, 250, 250), -1)
            for k in range(units):
                x1 = x0 + 1 + 30 * k
                cv2.rectangle(img, (x1, top), (x1 + 28, bottom), color, -1)
                cv2.rectangle(img, (x1 + 6, top + 30), (x1 + 22, top + 60), (255, 255, 255), -1)
    return img


def write_supervisely(root: Path, name: str = "shelf_01.jpg", folders: tuple[str, str] = ("img", "ann")) -> Path:
    products, prices = boxes()
    img, ann = folders
    (root / "ds" / img).mkdir(parents=True, exist_ok=True)
    (root / "ds" / ann).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "ds" / img / name), image(), [cv2.IMWRITE_JPEG_QUALITY, 95])
    objects = [
        {"classTitle": cls, "geometryType": "rectangle", "points": {"exterior": [[b[0], b[1]], [b[2], b[3]]], "interior": []}}
        for cls, group in (("Product", products), ("Price", prices))
        for b in group
    ]
    (root / "ds" / ann / f"{name}.json").write_text(json.dumps({"size": {"width": W, "height": H}, "objects": objects}))
    return root


def write_images_annotations(root: Path) -> Path:
    """The layout of the Supermarket Shelves download: images/ beside annotations/."""
    return write_supervisely(root, folders=("images", "annotations"))


def write_coco(root: Path, name: str = "shelf_01.jpg") -> Path:
    products, prices = boxes()
    (root / "images").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "images" / name), image())
    anns = []
    for cat, group in ((1, products), (2, prices)):
        for b in group:
            anns.append({"id": len(anns) + 1, "image_id": 7, "category_id": cat, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    coco = {
        "images": [{"id": 7, "file_name": name, "width": W, "height": H}],
        "annotations": anns,
        "categories": [{"id": 1, "name": "Product"}, {"id": 2, "name": "Price"}],
    }
    (root / "annotations.json").write_text(json.dumps(coco))
    return root


def write_voc(root: Path, name: str = "shelf_01.jpg") -> Path:
    products, prices = boxes()
    root.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / name), image())
    objs = "".join(
        f"<object><name>{cls}</name><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin><xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>"
        for cls, group in (("Product", products), ("Price", prices))
        for b in group
    )
    (root / "shelf_01.xml").write_text(
        f"<annotation><filename>{name}</filename><size><width>{W}</width><height>{H}</height></size>{objs}</annotation>"
    )
    return root


def write_sku110k(root: Path) -> Path:
    products, _ = boxes()
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    img = image()
    # Second image: the same shelf with the bottom row's third facing cleared, a clear gap.
    cleared = img.copy()
    cv2.rectangle(cleared, (310, 210), (460, 360), (170, 170, 170), -1)
    cv2.imwrite(str(root / "images" / "test_0.jpg"), img)
    cv2.imwrite(str(root / "images" / "test_1.jpg"), cleared)
    lines = []
    for name, keep in (("test_0.jpg", lambda b: True), ("test_1.jpg", lambda b: not (b[1] == 210 and 310 <= b[0] < 460))):
        for b in products:
            if keep(b):
                lines.append(f"{name},{int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])},object,{W},{H}")
    (root / "annotations" / "annotations_test.csv").write_text("\n".join(lines) + "\n")
    return root
