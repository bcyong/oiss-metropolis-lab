"""Exercise 4: reading the datasets and building the planogram from their boxes."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lab.oiss import check
from shelf import planogram as pg
from shelf.dataset import load_shelves, load_sku110k
from oiss_validate.core import gtin_check_digit_ok

import shelf_fixture as F

T = datetime(2026, 11, 17, 6, 0, tzinfo=timezone(timedelta(hours=-8)))


@pytest.mark.parametrize("writer", [F.write_supervisely, F.write_images_annotations, F.write_coco, F.write_voc])
def test_each_annotation_format_reads_the_same(tmp_path, writer):
    photos = load_shelves(writer(tmp_path / "ds"))
    assert [p.name for p in photos] == ["shelf_01"]
    assert (len(photos[0].products), len(photos[0].prices)) == (29, 8)
    assert (photos[0].width, photos[0].height) == (F.W, F.H)


def test_missing_dataset_says_where_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="04-shelf"):
        load_shelves(tmp_path / "nope")


def test_sku110k_reader(tmp_path):
    photos = load_sku110k(F.write_sku110k(tmp_path / "sku"))
    assert [p.path.name for p in photos] == ["test_0.jpg", "test_1.jpg"]
    assert len(photos[0].products) == 29 and len(photos[1].products) == 26
    assert len(load_sku110k(tmp_path / "sku", limit=1)) == 1


def test_gs1_02_numbers_are_valid_restricted_circulation():
    numbers = {pg.gs1_02(p, f) for p in range(1, 6) for f in range(1, 300)}
    assert len(numbers) == 5 * 299
    assert all(len(n) == 14 and n.startswith("02") and gtin_check_digit_ok(n) for n in numbers)


def test_planogram_from_tags_and_boxes(tmp_path):
    photo = load_shelves(F.write_supervisely(tmp_path / "ds"))[0]
    fx = pg.build([photo]).fixtures[0]
    assert fx.levels == 2
    by_id = {f.id: f for f in fx.facings}
    # Bottom row is level 0; tags left to right give the sequence.
    assert [f.id for f in fx.facings if f.level == 0] == [f"sec-01-s0-f0{i}" for i in range(4)]
    assert by_id["sec-01-s0-f00"].units == 5 and by_id["sec-01-s0-f00"].capacity == 5
    # A short facing still gets the capacity its width holds, and an empty one has no reference.
    assert (by_id["sec-01-s1-f02"].units, by_id["sec-01-s1-f02"].capacity) == (1, 5)
    assert by_id["sec-01-s1-f03"].units == 0 and by_id["sec-01-s1-f03"].reference is None
    assert by_id["sec-01-s1-f03"].capacity == 5


def test_store_layout_is_valid_oiss(tmp_path):
    photos = load_shelves(F.write_supervisely(tmp_path / "ds"))
    plan = pg.build(photos + photos)  # two sections from the same photo
    layout = check(pg.store_layout(plan, T))
    d = layout["data"]
    assert layout["oissstore"] == "lab-shelves" and layout["data"]["provenance"]["synthetic"] is True
    assert [f["id"] for f in d["fixtures"]] == ["sec-01", "sec-02"]
    assert len(d["shelves"]) == 4 and len(d["facings"]) == 16 and len(d["cameras"]) == 2
    assert len({f["gtin"] for f in d["facings"]}) == 16


def test_fetch_takes_the_folder_with_the_labels(tmp_path):
    # Pointing --from at the images folder alone still finds the annotations beside it.
    import subprocess
    import sys

    src = F.write_images_annotations(tmp_path / "dl") / "ds" / "images"
    dest = tmp_path / "data"
    script = Path(__file__).resolve().parents[1] / "fetch" / "supermarket_shelves.py"
    run = subprocess.run([sys.executable, str(script), "--from", str(src), "--dest", str(dest)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "taking the folder above it" in run.stdout and "1 photos, 37 boxes" in run.stdout
    assert [p.name for p in load_shelves(dest)] == ["shelf_01"]


def test_labels_in_two_folders_give_each_photo_once(tmp_path):
    root = F.write_images_annotations(tmp_path / "dl")
    F.write_supervisely(root)  # the same photo and labels again, under ds/img and ds/ann
    (root / "ds" / "annotations" / "._shelf_01.jpg.json").write_bytes(b"\x00\x05\x16\x07")  # a macOS fork
    photos = load_shelves(root)
    assert [p.name for p in photos] == ["shelf_01"] and len(photos[0].products) == 29
    from shelf.dataset import label_folders

    assert sorted(f.name for f in label_folders(root)) == ["ann", "annotations"]


def test_labels_that_make_no_box_are_counted(tmp_path):
    root = F.write_supervisely(tmp_path / "ds")
    ann = root / "ds" / "ann" / "shelf_01.jpg.json"
    a = json.loads(ann.read_text())
    a["objects"] += [
        {"classTitle": "Product", "points": {"exterior": [[5, 5]]}},
        {"classTitle": "Product", "points": {"exterior": [[-20, 10], [-5, 30]]}},  # wholly left of the photo
    ]
    ann.write_text(json.dumps(a))
    photo = load_shelves(root)[0]
    assert len(photo.products) == 29
    assert photo.dropped == {"fewer than two points": 1, "no area inside the photo": 1}


def test_a_tag_boxed_twice_makes_one_facing(tmp_path):
    from dataclasses import replace

    photo = load_shelves(F.write_supervisely(tmp_path / "ds"))[0]
    twice = replace(photo, prices=photo.prices + [photo.prices[3]])
    plan = pg.build([twice])
    assert len(plan.fixtures[0].facings) == len(pg.build([photo]).fixtures[0].facings)
    layout = check(pg.store_layout(plan, T))
    assert min(f["width"] for f in layout["data"]["facings"]) > 0
