import pytest

from lab.oiss import InvalidRecord, check, make_record, source_for
from lab.oiss.example import START, layout
from lab.oiss.pin import OISS_TAG, OISS_VERSION


def zone_metric(**overrides):
    args = dict(
        store="lab-example",
        device="cam-01",
        id="zm-1",
        subject="front-end",
        time=START.isoformat(),
        data={
            "window": {"start": "2026-11-17T08:45:00-08:00", "end": "2026-11-17T09:00:00-08:00"},
            "location": {"zone": "front-end"},
            "metrics": {"traffic": 5},
        },
    )
    args.update(overrides)
    return make_record("ZoneMetric", **args)


def test_envelope_fields():
    r = zone_metric()
    assert r["source"] == "urn:oiss:lab-example:lab:cam-01"
    assert r["type"] == "oiss.ZoneMetric"
    assert r["oissversion"] == "0.2"
    assert r["oissprivacy"] == "aggregate"
    assert r["dataschema"].endswith(f"/{OISS_TAG}/schemas/v0.2/zone-metric.schema.json")
    assert r["data"]["provenance"] == {"system": "oiss-metropolis-lab", "synthetic": True}
    check(r)


def test_synthetic_is_forced():
    r = zone_metric(data={**zone_metric()["data"], "provenance": {"system": "x", "synthetic": False}})
    assert r["data"]["provenance"]["synthetic"] is True


def test_model_goes_in_provenance():
    r = zone_metric(model={"name": "peoplenet", "version": "2.3"})
    assert r["data"]["provenance"]["model"] == {"name": "peoplenet", "version": "2.3"}


def test_layout_is_valid():
    check(layout())


def test_naive_time_is_refused():
    with pytest.raises(ValueError, match="UTC offset"):
        zone_metric(time=START.replace(tzinfo=None))


def test_unknown_type_is_refused():
    with pytest.raises(ValueError, match="unknown OISS record type"):
        make_record("Basket", store="s", device="d", id="1", subject="s", time=START, data={})


def test_bad_ids_are_refused():
    with pytest.raises(ValueError):
        source_for("lab example", "cam-01")


def test_invalid_record_lists_problems():
    bad = zone_metric(privacy="operational")  # ZoneMetric must be aggregate or restricted
    with pytest.raises(InvalidRecord) as err:
        check(bad)
    assert any(p.path == "oissprivacy" for p in err.value.problems)


def test_window_order_rule_is_enforced():
    data = zone_metric()["data"]
    data["window"] = {"start": data["window"]["end"], "end": data["window"]["start"]}
    with pytest.raises(InvalidRecord) as err:
        check(zone_metric(data=data))
    assert any(p.rule == "window-order" for p in err.value.problems)


def test_schema_links_use_the_release_tag():
    assert OISS_TAG == f"v{OISS_VERSION}"
    assert layout()["dataschema"].startswith(f"https://raw.githubusercontent.com/bcyong/oiss/{OISS_TAG}/schemas/v{OISS_VERSION}/")
