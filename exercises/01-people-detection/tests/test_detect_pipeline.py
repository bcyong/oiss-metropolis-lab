"""Exercise 1 end to end on a made-up two-camera testcase, with a blob finder in place of
PeopleNet, so CI checks the path from video to valid OISS ZoneMetric records without the
dataset or the model."""

import json
from datetime import datetime

import numpy as np
import pytest

from people_detection.models import Detector, SPECS
from people_detection.occupancy import FloorPoint, OccupancySeries, merge_views
from people_detection.perceive import Scenario
from people_detection.pipeline import run
from lab.oiss import check

import perceive_fixture as fx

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


def test_a_person_seen_by_two_cameras_counts_once():
    a = ("a", 1.0, 1.0, 0.9)
    b = ("b", 1.3, 1.1, 0.6)
    c = ("a", 1.2, 1.0, 0.8)  # same camera as a: a second person, not a second view
    merged = sorted(merge_views([a, b, c]), key=lambda p: p.cameras)
    assert [p.cameras for p in merged] == [("a",), ("a", "b")]
    assert merged[1].x == pytest.approx((1.2 * 0.8 + 1.3 * 0.6) / 1.4)  # b joins the nearer group


def test_windows_follow_the_clock():
    zones = [{"id": "z", "polygon": [{"x": 0, "y": 0}, {"x": 9, "y": 0}, {"x": 9, "y": 9}, {"x": 0, "y": 9}]}]
    series = OccupancySeries(zones, datetime.fromisoformat("2026-11-17T09:00:30-08:00"), 1.0)
    for f in range(90):
        series.add(f, [FloorPoint(1, 1, 0.5, ("a",))] * (2 if f >= 30 else 1))
    recs = series.records(model={"name": "m", "version": "1"}, scenario="900")
    assert [r["data"]["window"]["start"][11:19] for r in recs] == ["09:00:30", "09:01:00"]
    assert [r["data"]["metrics"]["peakOccupancy"] for r in recs] == [1, 2]
    for r in recs:
        check(r)


class FakeSession:
    """Answers like a PeopleNet ONNX session: one confident person in the middle."""

    class _T:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    def get_inputs(self):
        return [self._T("input_1:0", [1, 3, 544, 960])]

    def get_outputs(self):
        return [self._T("output_bbox/BiasAdd:0", [1, 12, 34, 60]), self._T("output_cov/Sigmoid:0", [1, 3, 34, 60])]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, names, feeds):
        (x,) = feeds.values()
        assert x.shape == (1, 3, 544, 960) and x.dtype == np.float32
        cov = np.zeros((1, 3, 34, 60), np.float32)
        bbox = np.zeros((1, 12, 34, 60), np.float32)
        cov[0, 0, 17, 30] = 0.9
        bbox[0, 0:4, 17, 30] = [1.0, 1.5, 1.0, 1.5]
        return [bbox, cov] if names[0].startswith("output_bbox") else [cov, bbox]


def test_detector_finds_tensors_by_name_and_scales_boxes_to_the_frame():
    det = Detector(SPECS["peoplenet"], session=FakeSession(), labels=("person", "bag", "face"))
    boxes, ms = det.infer(np.zeros((fx.H, fx.W, 3), np.uint8))
    (b,) = boxes
    assert b.label == "person" and b.score == pytest.approx(0.9) and ms >= 0
    cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
    assert cx == pytest.approx(30 * 16 * fx.W / 960, rel=0.05) and cy == pytest.approx(17 * 16 * fx.H / 544, rel=0.05)
