import json

from lab.oiss import check
from lab.verify import pipeline, retailaction, store
from lab.verify.feed import write_feed, write_mcap
from lab.verify.vlm import Checker
from lp_fixture import face_detector, intel_dataset, retailaction_dataset


def fake_vlm(body, key):
    """Says yes to concealment questions and counts three takes, except once."""
    prompt = body["messages"][0]["content"][0]["text"]
    if "how many separate items" in prompt:
        answer = {"takes": 3, "confidence": 0.75, "reason": "Three cans are taken from the same spot on the shelf.", "point": {"frame": 2, "x": 0.5, "y": 0.4}}
    else:
        answer = {"verdict": "yes", "confidence": 0.8, "reason": "A woman puts a box into her pocket."}
    return {"choices": [{"message": {"content": json.dumps(answer)}}]}


def test_end_to_end_writes_valid_oiss_and_logs(tmp_path):
    cands = pipeline.intel_candidates(intel_dataset(tmp_path / "intel"))
    cands += pipeline.retailaction_candidates(retailaction_dataset(tmp_path / "ra"), retailaction.SweepRule(), controls=5)
    assert [c.trigger for c in cands] == ["other"] * 3 + ["shelf_sweep"] * 2

    out = tmp_path / "out"
    checker = Checker(out / "vlm-cache", mode="live", transport=fake_vlm)
    outcomes, folder = pipeline.run(
        cands, out=out, detector=face_detector, detector_model={"name": "NVIDIA PeopleNet", "version": "test"},
        checker=checker, frames_per_clip=4, progress=lambda _: None,
    )
    assert folder == out / store.STORE / store.DATE
    # Every clip got a yes from the fake VLM, so five Incidents, each with its Evidence.
    incidents = [json.loads(line) for line in (folder / "incidents.jsonl").read_text().splitlines()]
    evidence = [json.loads(line) for line in (folder / "evidence.jsonl").read_text().splitlines()]
    assert len(incidents) == len(evidence) == 5
    for rec in incidents + evidence + [json.loads((folder / "store-layout.json").read_text())]:
        check(rec)
        assert rec["oissprivacy"] in ("restricted", "operational")
    first = incidents[0]["data"]
    assert first["status"] == "open" and first["evidence"] == [evidence[0]["id"]]
    assert "woman" not in first["summary"].lower()  # the VLM's words about a person never reach OISS
    assert {i["data"]["incidentType"] for i in incidents} == {"other", "shelf_sweep"}
    ev = evidence[0]["data"]
    assert ev["redaction"] == "people_blurred" and ev["accessRoles"] == ["asset_protection", "store_manager"]
    assert (out / store.STORE / ev["uri"]).exists()
    assert ev["retainUntil"].startswith("2027-02-22")  # 90 days

    alerts = [json.loads(line) for line in (out / "alerts.jsonl").read_text().splitlines()]
    assert len(alerts) == 5 and alerts[3]["trigger"]["incidentType"] == "shelf_sweep" and alerts[3]["vlm"]["takes"] == 3
    assert (out / "review-log.jsonl").read_text() == ""
    report = (out / "report.md").read_text()
    assert "| intel | 3 | 33% (1 of 3) | 33% (1 of 3) | 100% (1 of 1) |" in report
    assert "| retailaction | 2 | 50% (1 of 2) | 50% (1 of 2) | 100% (1 of 1) |" in report

    assert "inc-2026-11-24-001" in write_feed(outcomes, out).read_text()
    assert write_mcap(outcomes, tmp_path / "lp.mcap").stat().st_size > 0


def test_clips_fit_in_one_store_day():
    assert store.slot(1).isoformat() == "2026-11-24T10:04:00-08:00"
    assert store.slot(999, 1000) < store.OPEN.replace(hour=22)


def test_no_verdict_goes_to_the_review_log_only(tmp_path):
    cands = pipeline.intel_candidates(intel_dataset(tmp_path / "intel"))

    def says_no(body, key):
        return {"choices": [{"message": {"content": '{"verdict": "no", "confidence": 0.7, "reason": "The box goes into a basket."}'}}]}

    out = tmp_path / "out"
    outcomes, folder = pipeline.run(
        cands, out=out, detector=face_detector, detector_model={"name": "NVIDIA PeopleNet"},
        checker=Checker(out / "cache", mode="live", transport=says_no), progress=lambda _: None,
    )
    assert (folder / "incidents.jsonl").read_text() == "" and (folder / "evidence.jsonl").read_text() == ""
    assert len((out / "review-log.jsonl").read_text().splitlines()) == 3
    assert not (out / store.STORE / "evidence").exists()  # nothing is stored for a no
