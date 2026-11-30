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
