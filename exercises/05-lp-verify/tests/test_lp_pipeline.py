import json

from lab.oiss import check
from lp_verify import pipeline, retailaction, store
from lp_verify.feed import write_feed, write_layout, write_mcap
import numpy as np

from lp_verify.vlm import CELL_WIDTH, DEFAULT_MODEL, MAX_FRAMES, SWEEP_PROMPT, Checker, tile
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
    # Intel's descriptions show no concealment, so even one that says "pocket" is an innocent control.
    assert [c.truth for c in cands if c.source == "intel"] == [False] * 3

    out = tmp_path / "out"
    checker = Checker(out / "vlm-cache", mode="live", transport=fake_vlm)
    outcomes, folder = pipeline.run(
        cands, out=out, detector=face_detector, detector_model={"name": "NVIDIA PeopleNet", "version": "test"},
        checker=checker, frames_per_clip=4, progress=lambda _: None,
    )
    assert folder == out / "oiss" / store.STORE / store.DATE
    # Every clip got a yes from the fake VLM, so five Incidents, each with its Evidence.
    incidents = [json.loads(line) for line in (folder / "incidents.jsonl").read_text().splitlines()]
    evidence = [json.loads(line) for line in (folder / "evidence.jsonl").read_text().splitlines()]
    assert len(incidents) == len(evidence) == 5
    for rec in incidents + evidence + [json.loads((folder / "store-layout.json").read_text())]:
        check(rec)
        assert rec["oissversion"] == "0.3"
        assert rec["oissprivacy"] in ("restricted", "operational")
    assert {r["data"]["provenance"]["sourceKind"] for r in incidents + evidence} == {"loss_prevention"}
    first = incidents[0]["data"]
    assert first["status"] == "open" and first["evidence"] == [evidence[0]["id"]]
    assert "woman" not in first["summary"].lower()  # the VLM's words about a person never reach OISS
    assert {i["data"]["incidentType"] for i in incidents} == {"other", "shelf_sweep"}
    ev = evidence[0]["data"]
    assert ev["redaction"] == "people_blurred" and ev["accessRoles"] == ["asset_protection", "store_manager"]
    assert (out / "oiss" / store.STORE / ev["uri"]).exists()
    assert ev["retainUntil"].startswith("2027-02-22")  # 90 days

    reports = out / "reports"
    alerts = [json.loads(line) for line in (reports / "alerts.jsonl").read_text().splitlines()]
    assert len(alerts) == 5 and alerts[3]["trigger"]["incidentType"] == "shelf_sweep" and alerts[3]["vlm"]["takes"] == 3
    assert (reports / "review-log.jsonl").read_text() == ""
    report = (reports / "report.md").read_text()
    assert "| intel | 3 | 0% (0 of 3) | 0% (0 of 3) | n/a |" in report
    assert "| retailaction | 2 | 50% (1 of 2) | 50% (1 of 2) | 100% (1 of 1) |" in report

    feed = write_feed(outcomes, reports)
    assert "inc-2026-11-24-001" in feed.read_text()
    assert (feed.parent / "../oiss" / store.STORE / ev["uri"]).exists()  # the feed plays the evidence clips from oiss/
    assert write_mcap(outcomes, out / "mcap" / "lp-verify.mcap").stat().st_size > 0
    layout = json.loads(write_layout(out / "mcap" / "lp-verify.layout.json").read_text())
    assert layout["configById"]["Image!frames"]["imageMode"]["imageTopic"] == "/lp/frames"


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
    assert len((out / "reports" / "review-log.jsonl").read_text().splitlines()) == 3
    assert not (out / "oiss" / store.STORE / "evidence").exists()  # nothing is stored for a no


def test_run_folder_is_named_for_the_vlm(tmp_path):
    assert Checker(tmp_path, DEFAULT_MODEL, mode="replay").folder == "nemotron-3-nano-omni-30b-a3b-reasoning"
    assert Checker(tmp_path, "nvidia/cosmos3-nano-reasoner", mode="replay").folder == "cosmos3-nano-reasoner"
    assert Checker(tmp_path, mode="off").folder == "no-vlm"


def test_the_vlm_sees_every_frame_in_numbered_grids(tmp_path):
    sent = []

    def counts_images(body, key):
        sent.append([part for part in body["messages"][0]["content"] if part["type"] == "image_url"])
        return {"choices": [{"message": {"content": '{"takes": 3, "point": {"frame": 30, "x": 0.5, "y": 0.5}}'}}]}

    frames = [np.full((60, 80, 3), i, np.uint8) for i in range(30)]
    verdict = Checker(tmp_path, mode="live", transport=counts_images).ask(SWEEP_PROMPT.format(n=30), frames, 3)
    assert len(sent[0]) == 8  # 30 frames, four to an image
    assert verdict.takes == 3 and verdict.point["frame"] == 29  # the model numbers frames across grids
    grids = tile(frames)
    assert len(grids) == 8 and grids[0].shape == (2 * 240, 2 * CELL_WIDTH, 3)
    assert MAX_FRAMES == 48
