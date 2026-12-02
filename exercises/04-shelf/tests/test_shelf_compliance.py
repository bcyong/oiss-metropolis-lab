"""Exercise 4: reading facings, the two-look rule, the swap test and the OISS day."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from shelf import compliance as c
from shelf import embed, pipeline
from shelf import planogram as pg
from shelf.boxes import EMPTY, Box
from shelf.dataset import load_shelves
from shelf.detectors import Labels
from shelf.edits import second_look, swap

import shelf_fixture as F

START = datetime(2026, 11, 17, 7, 0, tzinfo=timezone(timedelta(hours=-8)))


@pytest.fixture
def shelf(tmp_path):
    photo = load_shelves(F.write_supervisely(tmp_path / "ds"))[0]
    plan = pg.build([photo])
    fx = plan.fixtures[0]
    image = photo.image()
    emb = embed.Color()
    return photo, plan, fx, image, emb, c.References.build(fx, image, emb)


def test_status_thresholds():
    assert [c.status_of(v) for v in (0.0, 0.025, 0.05, 0.2, 0.25, 1.0)] == [
        "out_of_stock", "out_of_stock", "low_stock", "low_stock", "in_stock", "in_stock"
    ]


def test_reads_from_the_dataset_boxes(shelf):
    photo, plan, fx, image, emb, refs = shelf
    reads = {r.facing: r for r in c.read_fixture(fx, image, photo.products, refs, emb)}
    assert (reads["sec-01-s1-f02"].status, reads["sec-01-s1-f02"].fill) == ("low_stock", 0.2)
    assert (reads["sec-01-s1-f03"].status, reads["sec-01-s1-f03"].observed_gtin) == ("out_of_stock", None)
    assert reads["sec-01-s0-f02"].fill == 0.6
    assert all(not r.flags for r in reads.values())
    assert all(r.observed_gtin == plan.facing(f).gtin for f, r in reads.items() if r.units)


def test_empty_shelf_boxes_cap_the_fill(shelf):
    photo, plan, fx, image, emb, refs = shelf
    f = plan.facing("sec-01-s0-f00")
    empty = Box(f.region.x1 + f.region.w / 2, f.region.y1, f.region.x2, f.region.y2, EMPTY, 0.9)
    reads = {r.facing: r for r in c.read_fixture(fx, image, photo.products + [empty], refs, emb)}
    assert reads["sec-01-s0-f00"].fill == 0.5


def test_swapped_items_are_flagged_misplaced(shelf):
    photo, plan, fx, image, emb, refs = shelf
    a, b = plan.facing("sec-01-s1-f00"), plan.facing("sec-01-s0-f01")
    edited = swap(image, photo, a, b)
    reads = {r.facing: r for r in c.read_fixture(fx, edited, photo.products, refs, emb)}
    assert reads[a.id].flags == ["misplaced_item"] and reads[a.id].observed_gtin == b.gtin
    assert reads[b.id].flags == ["misplaced_item"] and reads[b.id].observed_gtin == a.gtin
    assert sum(bool(r.flags) for r in reads.values()) == 2


def test_swap_needs_a_product_on_both_facings(shelf):
    photo, plan, fx, image, emb, refs = shelf
    with pytest.raises(ValueError, match="empty"):
        swap(image, photo, plan.facing("sec-01-s1-f00"), plan.facing("sec-01-s1-f03"))


def test_a_read_must_hold_for_both_looks(shelf):
    photo, plan, fx, image, emb, refs = shelf
    first = c.read_fixture(fx, image, photo.products, refs, emb)
    # The second look misses the low facing's only unit: that facing is held back.
    fewer = [p for p in photo.products if not (310 <= p.x1 < 460 and p.y1 == 40)]
    second = c.read_fixture(fx, second_look(image), fewer, refs, emb)
    kept, held = c.agree(first, second)
    assert held == ["sec-01-s1-f02"]
    assert len(kept) == len(fx.facings) - 1


def test_pipeline_writes_a_valid_oiss_day(tmp_path):
    photos = load_shelves(F.write_supervisely(tmp_path / "ds"))
    out = tmp_path / "out"
    mcap = out / "mcap"
    res = pipeline.run(photos, Labels(), embed.Color(), out, START, swap_pair=("sec-01-s1-f00", "sec-01-s0-f01"), mcap=mcap)
    day = out / "oiss" / "lab-shelves" / "2026-11-17"
    assert res.day == day
    obs = [json.loads(line) for line in (day / "shelf-observations.jsonl").read_text().splitlines()]
    ev = [json.loads(line) for line in (day / "evidence.jsonl").read_text().splitlines()]
    assert len(obs) == 8 and res.observations == 8
    # Evidence backs the low, the empty and the two misplaced facings, and its sha256 matches the crop.
    assert {e["data"]["location"]["facing"] for e in ev} == {"sec-01-s1-f02", "sec-01-s1-f03", "sec-01-s1-f00", "sec-01-s0-f01"}
    for e in ev:
        crop = out / "oiss" / "lab-shelves" / e["data"]["uri"]
        assert hashlib.sha256(crop.read_bytes()).hexdigest() == e["data"]["sha256"]
        assert e["data"]["redaction"] == "cropped_to_shelf" and e["oissprivacy"] == "restricted"
    with_ev = [o for o in obs if o["data"].get("evidence")]
    assert {o["subject"] for o in with_ev} == {e["data"]["location"]["facing"] for e in ev}
    assert all(o["data"]["provenance"]["synthetic"] for o in obs)
    assert json.loads((out / "oiss" / "index.json").read_text())["days"][0]["store"] == "lab-shelves"
    report = res.report.read_text()
    assert "2 of 2 swapped facings flagged misplaced_item" in report
    assert res.report == out / "reports" / "compliance.md"
    assert (out / "reports" / "shelf_01.jpg").exists() and (out / "reports" / "shelf_01-swapped.jpg").exists()
    assert (out / "reports" / "planogram.json").exists()
    assert (mcap / "shelves.mcap").stat().st_size > 0
    layout = json.loads((mcap / "shelves.layout.json").read_text())
    image = layout["configById"]["Image!cam0"]["imageMode"]
    assert image["imageTopic"] == "/shelf-cam-01/image" and "/shelf-cam-01/facings" in image["annotations"]
    assert layout["configById"]["RawMessages!observations"]["topicPath"] == "/oiss/shelf_observations"


def test_command_line_run(tmp_path, capsys):
    from shelf.__main__ import main

    data = F.write_supervisely(tmp_path / "ds")
    assert main(["info", "--data", str(data)]) == 0
    printed = capsys.readouterr().out
    assert "8 facings, 1 with no product" in printed and "1 marked * usable" in printed
    assert main(["run", "--data", str(data), "--out", str(tmp_path / "o"), "--mcap"]) == 0
    printed = capsys.readouterr().out
    assert '"sent": 8' in printed and "recordings in mcap/" in printed
    assert (tmp_path / "o" / "oiss" / "index.json").exists() and (tmp_path / "o" / "mcap" / "shelves.layout.json").exists()
    assert main(["run", "nope", "--data", str(data)]) == 2
    assert main(["run", "--data", str(data), "--swap", "sec-01-s1-f00", "sec-09-s0-f00"]) == 2


def test_default_run_skips_photos_without_a_usable_planogram(tmp_path):
    from dataclasses import replace

    from shelf.__main__ import _pick

    good = load_shelves(F.write_supervisely(tmp_path / "ds"))[0]
    no_tags = replace(good, name="no_tags", prices=[])
    assert [p.name for p in _pick([no_tags, good], [], 5)] == ["shelf_01"]
    assert [p.name for p in _pick([no_tags, good], ["no_tags"], 5)] == ["no_tags"]
