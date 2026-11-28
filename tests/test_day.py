import json
from pathlib import Path

import pytest

from lab.oiss import Day, InvalidRecord
from lab.oiss import example
from lab.oiss.day import FILES
from test_records import zone_metric

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_writes_the_simulator_layout(tmp_path):
    folder = example.day().write(tmp_path)
    names = {p.name for p in folder.iterdir()}
    assert names == {"store-layout.json", "manifest.json", *FILES.values()}
    index = json.loads((tmp_path / "index.json").read_text())
    assert index == {"days": [{"store": "lab-example", "date": "2026-11-17", "path": "lab-example/2026-11-17/"}]}
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["files"]["zone-metrics.jsonl"]["records"] == 4


def test_committed_fixtures_match_the_example(tmp_path):
    example.day().write(tmp_path)
    written = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())
    committed = sorted(p.relative_to(FIXTURES) for p in FIXTURES.rglob("*") if p.is_file())
    assert written == committed
    for rel in written:
        assert (tmp_path / rel).read_text() == (FIXTURES / rel).read_text(), (
            f"{rel} changed; run `uv run python -m lab.oiss.example fixtures` and commit it"
        )


def test_index_keeps_other_days(tmp_path):
    example.day().write(tmp_path)
    other = Day(example.layout(), "2026-11-18")
    other.write(tmp_path)
    days = json.loads((tmp_path / "index.json").read_text())["days"]
    assert [d["date"] for d in days] == ["2026-11-17", "2026-11-18"]


def test_refuses_a_zone_not_in_the_layout():
    day = Day(example.layout(), "2026-11-17")
    data = zone_metric()["data"]
    data["location"] = {"zone": "aisle-07"}
    with pytest.raises(InvalidRecord) as err:
        day.add(zone_metric(subject="aisle-07", data=data))
    assert any(p.rule == "day-layout" for p in err.value.problems)


def test_refuses_another_store():
    day = Day(example.layout(), "2026-11-17")
    with pytest.raises(InvalidRecord) as err:
        day.add(zone_metric(store="lab-other"))
    assert any(p.rule == "day-store" for p in err.value.problems)


def test_refuses_duplicate_ids():
    day = Day(example.layout(), "2026-11-17")
    day.add(zone_metric())
    with pytest.raises(InvalidRecord):
        day.add(zone_metric())


def test_needs_a_store_layout():
    with pytest.raises(ValueError, match="StoreLayout"):
        Day(zone_metric(), "2026-11-17")
