"""Exercise 1 end to end on a made-up two-camera testcase, with a blob finder in place of
PeopleNet, so CI checks the path from video to valid OISS ZoneMetric records without the
dataset or the model."""

import json
from datetime import datetime

import pytest

import lab.perceive.synthetic as fx
from lab.oiss import check
from lab.perceive.dataset import Scenario
from people_detection.pipeline import run

START = datetime.fromisoformat("2026-11-17T09:00:00-08:00")


@pytest.fixture
def scenario(tmp_path):
    return Scenario(fx.write(tmp_path / "perceive"), fx.CASE)


def test_frames_read_left_sensor_of_each_camera_in_step(scenario):
    frames = list(scenario.frames(limit=3))
    assert [n for n, _ in frames] == [0, 1, 2]
    assert set(frames[0][1]) == set(fx.CAMS) and frames[0][1]["C0000001_v1"].shape == (fx.H, fx.W, 3)


def test_run_writes_a_valid_store_day_and_scores_against_ground_truth(scenario, tmp_path):
    out = tmp_path / "out"
    mcap = tmp_path / "run.mcap"
    results = run([scenario], fx.BlobDetector(), out, START, mcap=mcap, zones_dir=tmp_path / "no-zones", log=lambda *_: None)
    (result,) = results
    assert result.frames == fx.FRAMES and len(result.latency_ms) == 2 * fx.FRAMES

    day = out / "lab-tracking" / "2026-11-17"
    names = {p.name for p in day.iterdir()}
    assert {"manifest.json", "store-layout.json", "zone-metrics.jsonl"} <= names
    (rec,) = [json.loads(line) for line in (day / "zone-metrics.jsonl").read_text().splitlines()]
    check(rec)
    assert rec["data"]["location"] == {"zone": "sales-floor"}
    assert rec["data"]["window"] == {"start": "2026-11-17T09:00:00.000-08:00", "end": "2026-11-17T09:00:02.000-08:00"}
    # one walker for 30 frames, a second person from frame 10: 1 + 20/30 on average, 2 at peak
    assert rec["data"]["metrics"]["avgOccupancy"] == pytest.approx(1.67, abs=0.01)
    assert rec["data"]["metrics"]["peakOccupancy"] == 2
    prov = rec["data"]["provenance"]
    assert prov["model"]["name"] == "Blob finder" and prov["synthetic"] is True

    s = result.score
    assert s["recall"] == pytest.approx(1.0) and s["precision"] == pytest.approx(1.0)
    assert s["meanPositionErrorM"] < 0.25
    assert (out / "reports" / f"{fx.CASE}-test-blobs.md").read_text().startswith("#")
    assert mcap.stat().st_size > 10_000

    layout = json.loads((tmp_path / "run.layout.json").read_text())
    text = json.dumps(layout)
    for cam in fx.CAMS:
        cid = cam.lower().replace("_", "-")
        assert f'"/{cid}/image"' in text and f'"/{cid}/people"' in text and f'"/{cid}/ground_truth"' in text
    assert "/floor/people.counts[0].truth" in text and "/oiss/zone_metrics" in text

    # The app's import format: every panel in the mosaic tree has a config, and none is spare.
    def leaves(node):
        return [node] if isinstance(node, str) else leaves(node["first"]) + leaves(node["second"])

    assert sorted(leaves(layout["layout"])) == sorted(layout["configById"])
    assert all("!" in pid for pid in layout["configById"])


def test_floor_message_lists_counts_cameras_and_truth():
    from lab.detectors.boxes import Detection
    from lab.perceive.occupancy import FloorPoint
    from people_detection.pipeline import floor_message

    zones = [{"id": "front", "polygon": [{"x": 0, "y": 0}, {"x": 2, "y": 0}, {"x": 2, "y": 2}, {"x": 0, "y": 2}]}]
    people = [FloorPoint(1.0, 1.0, 0.9, ("C1",))]
    points = [("C1", 1.0, 1.0, 0.9)]
    dets = {"C1": [Detection("person", 0.9, 0, 0, 10, 20), Detection("bag", 0.5, 0, 0, 5, 5)], "C2": []}
    import numpy as np

    msg = floor_message(zones, people, points, dets, np.array([[1.1, 1.0], [5.0, 5.0]]))
    assert msg["counts"] == [{"zone": "front", "people": 1, "truth": 1}]
    assert msg["zones"] == {"front": 1}
    assert msg["cameras"] == [{"camera": "c1", "boxes": 1, "onFloor": 1}, {"camera": "c2", "boxes": 0, "onFloor": 0}]
    assert len(msg["truth"]) == 2


def test_sweep_scores_every_setup_and_threshold(scenario):
    from people_detection.sweep import SETUPS, markdown, sweep

    rows = sweep(scenario, "peoplenet", "cpu", START, limit=10, thresholds=(0.9, 0.5), detector_factory=lambda t: fx.BlobDetector(), log=lambda *_: None)
    assert [(r["setup"], r["threshold"]) for r in rows] == [(name, t) for name, *_ in SETUPS for t in (0.5, 0.9)]
    plain = rows[0]
    assert plain["recall"] == pytest.approx(1.0) and plain["precision"] == pytest.approx(1.0)
    strict = rows[1]  # the blobs score 0.8, so a 0.9 cut-off drops them all
    assert strict["recall"] == 0.0
    assert "**(best)**" in markdown(fx.CASE, "Blob finder", 10, rows)


def test_score_says_which_cameras_miss_and_how_far_off_they_are():
    import numpy as np

    from lab.perceive.occupancy import FloorPoint
    from people_detection.score import Score, markdown

    zones = [{"id": "z", "polygon": [{"x": 0, "y": 0}, {"x": 9, "y": 0}, {"x": 9, "y": 9}, {"x": 0, "y": 9}]}]
    s = Score()
    truth = np.array([[1.0, 1.0], [5.0, 5.0]])
    s.add(zones, [FloorPoint(1.1, 1.0, 0.9, ("a", "b")), FloorPoint(6.5, 5.0, 0.9, ("c",))], truth)
    out = s.summary()
    assert out["byCamera"] == {"a": {"matched": 1, "unmatched": 0}, "b": {"matched": 1, "unmatched": 0}, "c": {"matched": 0, "unmatched": 1}}
    assert out["unmatchedNearestTruthM"] == 1.5 and out["precision"] == 0.5 and out["recall"] == 0.5
    assert "| c | 0 | 1 |" in markdown("x", "m", out)
