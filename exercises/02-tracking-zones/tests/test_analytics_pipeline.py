"""Exercise 2 end to end on the lab's made-up two-camera testcase (lab.perceive.synthetic), with a
blob finder in place of PeopleNet: video -> floor tracks -> zone KPIs -> valid OISS
ZoneMetric records, scored against the testcase's ground truth."""

import json
from datetime import datetime

import pytest

from lab.detectors.boxes import Detection

from tracking_zones.__main__ import main
from tracking_zones.pipeline import TRUTH, recording_path, run
from lab.perceive.dataset import Scenario
from lab.oiss import check

from lab.perceive import synthetic as fx

START = datetime.fromisoformat("2026-11-17T09:00:00-08:00")


def box(x0, y0, x1, y1):
    return [{"x": x0, "y": y0}, {"x": x1, "y": y0}, {"x": x1, "y": y1}, {"x": x0, "y": y1}]


# The fixture's floor is 7 x 6 m. The walker goes east along y = 3 from x = 1.5 to 3.5; the
# second shopper stands at (5.2, 3.5) from frame 10.
ZONES = {
    "zones": [
        {"id": "entrance", "name": "Entrance", "kind": "entrance", "polygon": box(0, 0, 2.5, 6)},
        {"id": "aisle-01", "name": "Aisle 1", "kind": "aisle", "polygon": box(2.5, 0, 4.5, 6)},
        {"id": "front-end", "name": "Front end", "kind": "front_end", "polygon": box(4.5, 0, 7, 6)},
    ],
    "lines": [{"id": "front-door", "zone": "entrance", "from": {"x": 2.5, "y": 6}, "to": {"x": 2.5, "y": 0}}],
    "queues": [{"zone": "front-end", "minSeconds": 0.5}],
}


@pytest.fixture
def setup(tmp_path):
    scenario = Scenario(fx.write(tmp_path / "perceive"), fx.CASE)
    zones = tmp_path / "zones"
    zones.mkdir()
    (zones / f"{fx.SCENE}.zones.json").write_text(json.dumps(ZONES))
    return scenario, zones


def metrics(out):
    lines = (out / "oiss" / "lab-tracking" / "2026-11-17" / "zone-metrics.jsonl").read_text().splitlines()
    recs = [json.loads(line) for line in lines]
    for r in recs:
        check(r)
    return {r["subject"]: r["data"]["metrics"] for r in recs}, recs


def test_run_tracks_scores_and_writes_valid_zone_metrics(setup, tmp_path):
    scenario, zones = setup
    out, cache = tmp_path / "out", tmp_path / "cache"
    mcap = out / "mcap"
    (res,) = run([scenario], fx.BlobDetector(), out, START, mcap=mcap, zones_dir=zones, cache_dir=cache, log=lambda *_: None)
    assert res.frames == fx.FRAMES and res.tracks == 2

    m, recs = metrics(out)
    assert m["entrance"]["traffic"] == 1  # crossed the door line once, going in
    assert m["aisle-01"]["traffic"] == 1
    assert m["front-end"] == pytest.approx({"traffic": 1, "avgOccupancy": 0.67, "peakOccupancy": 1, "avgDwellSeconds": 1.3, "queueLength": 1}, abs=0.01)
    assert all(r["data"]["provenance"]["model"]["name"] == "Blob finder" for r in recs)
    layout = json.loads((out / "oiss" / "lab-tracking" / "2026-11-17" / "store-layout.json").read_text())
    assert [z["id"] for z in layout["data"]["zones"]] == ["entrance", "aisle-01", "front-end"]

    assert res.tracking["MOTA"] == 1.0 and res.tracking["IDF1"] == 1.0
    assert res.kpis["meanAbsoluteError"]["traffic"] == 0
    assert res.kpis["meanAbsoluteError"]["queueLength"] == 0
    # everything in one folder, as in exercise 1: oiss/ for the store day, reports/ for scores
    # and heatmaps, mcap/ for one recording per testcase
    assert {p.name for p in out.iterdir()} == {"oiss", "reports", "mcap"}
    report = out / "reports" / fx.CASE
    assert report.with_suffix(".md").read_text().startswith("# ")
    assert (out / "reports" / f"{fx.CASE}-heatmap.png").stat().st_size > 1000
    recording = mcap / f"{fx.CASE}.mcap"
    assert recording_path(mcap, fx.CASE) == recording
    assert recording.with_suffix(".layout.json").exists()
    data = recording.read_bytes()
    assert b"/floor/scene" in data and b"/floor/heatmap" in data and b"/c0000001-v1/tracks" in data

    # The boxes were saved, so a rerun with a new zone layout skips the detector entirely.
    assert list(cache.iterdir())

    class NoDetector(fx.BlobDetector):
        def infer(self, image):
            raise AssertionError("the detector ran although its boxes were saved")

    (again,) = run([scenario], NoDetector(), tmp_path / "out2", START, zones_dir=zones, cache_dir=cache, log=lambda *_: None)
    assert [r["data"]["metrics"] for r in again.records] == [r["data"]["metrics"] for r in res.records]


def test_ground_truth_source_needs_no_model(setup, tmp_path):
    scenario, zones = setup
    (res,) = run([scenario], TRUTH, tmp_path / "out", START, zones_dir=zones, log=lambda *_: None)
    m, recs = metrics(tmp_path / "out")
    assert m["front-end"]["queueLength"] == 1 and m["entrance"]["traffic"] == 1
    assert recs[0]["source"] == "urn:oiss:lab-tracking:lab:ground-truth-analytics"
    assert res.tracking is None


def test_cli_plan_and_run(setup, tmp_path, capsys):
    scenario, zones = setup
    data = scenario.root
    assert main(["plan", fx.CASE, "--data", str(data), "--zones-dir", str(zones), "--out", str(tmp_path / "plan")]) == 0
    assert (tmp_path / "plan" / f"{fx.SCENE}.png").exists()
    assert main(["plan", fx.CASE, "--data", str(data), "--zones-dir", str(tmp_path / "none"), "--out", str(tmp_path / "plan")]) == 0
    assert "starter zones file" in capsys.readouterr().out
    assert "queues" in json.loads((tmp_path / "plan" / f"{fx.SCENE}.zones.json").read_text())
    out = tmp_path / "cli"
    assert main(["run", fx.CASE, "--truth", "--data", str(data), "--zones-dir", str(zones), "--out", str(out)]) == 0
    assert "traffic" in (out / "oiss" / "lab-tracking" / "2026-11-17" / "zone-metrics.jsonl").read_text()
    assert main(["run", fx.CASE, "--truth", "--data", str(data), "--zones-dir", str(zones), "--out", str(out), "--mcap"]) == 0
    assert (out / "mcap" / f"{fx.CASE}.mcap").exists()  # --mcap with no folder records to <out>/mcap


def test_a_recording_file_name_gets_the_testcase_added():
    from pathlib import Path

    assert recording_path(Path("out/analytics.mcap"), fx.CASE) == Path(f"out/analytics-{fx.CASE}.mcap")


def test_offsets_move_each_cameras_floor_points(setup, tmp_path):
    from lab.perceive.offsets import FloorOffsets

    scenario, zones = setup
    steps = {c.name: (0.4, 0.0) for c in scenario.cameras}  # every camera puts shoppers 0.4 m east
    (base,) = run([scenario], fx.BlobDetector(), tmp_path / "a", START, zones_dir=zones, log=lambda *_: None)
    (moved,) = run([scenario], fx.BlobDetector(), tmp_path / "b", START, zones_dir=zones, offsets=FloorOffsets(steps), log=lambda *_: None)
    assert moved.tracking["MOTP"] == pytest.approx(base.tracking["MOTP"] + 0.4, abs=0.05)


def test_commands_find_the_repos_shared_folders():
    from tracking_zones.__main__ import DATA, ROOT

    assert (ROOT / "pyproject.toml").exists() and (ROOT / "lab").is_dir()
    assert DATA == ROOT / "data" / "perceive"


class LampDetector(fx.BlobDetector):
    """The blob finder plus a lamp it takes for a person, in the same spot in every frame."""

    def infer(self, image):
        dets, ms = super().infer(image)
        return dets + [Detection("person", 0.8, 400.0, 560.0, 460.0, 620.0)], ms


def test_ignore_zones_drop_what_isnt_a_person(setup, tmp_path):
    from lab.detectors.ignore import IgnoreZone, IgnoreZones

    scenario, zones = setup
    (fooled,) = run([scenario], LampDetector(), tmp_path / "a", START, zones_dir=zones, log=lambda *_: None)
    assert fooled.tracks > 2 and fooled.tracking["MOTA"] < 1.0
    lamp = IgnoreZones({c.name: [IgnoreZone(400, 560, 460, 620, source="drawn")] for c in scenario.cameras})
    mcap = tmp_path / "rec"
    (fixed,) = run([scenario], LampDetector(), tmp_path / "b", START, zones_dir=zones, ignore=lamp, mcap=mcap, log=lambda *_: None)
    assert fixed.tracks == 2 and fixed.tracking["MOTA"] == 1.0
    assert b"/c0000001-v1/ignore" in (mcap / f"{fx.CASE}.mcap").read_bytes()


def test_cache_names_the_detection_options():
    from lab.detectors.views import ViewDetector
    from tracking_zones.pipeline import detection_tag

    class Cut(fx.BlobDetector):
        threshold = 0.2

    assert detection_tag(fx.BlobDetector()) == ""
    assert detection_tag(Cut()) == "-t0.2"
    assert detection_tag(ViewDetector(Cut(), rotations=(0, 90, 180, 270), letterbox=True)) == "-t0.2-lb-r0-90-180-270"


def test_recording_comes_with_a_foxglove_layout(setup, tmp_path):
    scenario, zones = setup
    mcap = tmp_path / "run.mcap"  # a file name still works: one file per testcase beside it
    run([scenario], fx.BlobDetector(), tmp_path / "out", START, mcap=mcap, zones_dir=zones, log=lambda *_: None)
    recording = tmp_path / f"run-{fx.CASE}.mcap"
    data = recording.read_bytes()
    assert b"/c0000001-v1/ground_truth" in data and b"/analytics/zones" in data
    layout = json.loads(recording.with_suffix(".layout.json").read_text())
    config = layout["configById"]
    images = [c for k, c in config.items() if k.startswith("Image!")]
    assert sorted(c["imageMode"]["imageTopic"] for c in images) == ["/c0000001-v1/image", "/c0000002-v1/image"]
    assert config["3D!floor"]["followTf"] == "floor"
    plotted = [p["value"] for k, c in config.items() if k.startswith("Plot!") for p in c["paths"]]
    assert "/analytics/zones.zones[2].queueLength" in plotted  # front-end, the checkout line
    assert "/analytics/zones.zones[0].truthOccupancy" in plotted

    def panels(node):
        return [node] if isinstance(node, str) else panels(node["first"]) + panels(node["second"])

    assert sorted(panels(layout["layout"])) == sorted(config)  # every panel placed, none missing


def test_zone_message_lists_zones_in_order_with_the_truth_beside_them(setup):
    from lab.perceive.store import FloorFrame
    from tracking_zones.recording import zone_message
    from tracking_zones.zones import load

    scenario, zones_dir = setup
    zones = load(fx.SCENE, FloorFrame.from_bounds(scenario.floor_bounds), zones_dir)
    lab = {"entrance": {"occupancy": 1, "trafficSoFar": 1}, "front-end": {"occupancy": 2, "trafficSoFar": 2, "queueLength": 1}}
    truth = {"front-end": {"occupancy": 3, "trafficSoFar": 3, "queueLength": 2}}
    msg = zone_message(zones, lab, truth)
    assert [z["id"] for z in msg["zones"]] == ["entrance", "aisle-01", "front-end"]
    assert msg["zones"][2] == {"id": "front-end", "occupancy": 2, "trafficSoFar": 2, "queueLength": 1, "truthOccupancy": 3, "truthQueueLength": 2}
    assert msg["zones"][1] == {"id": "aisle-01", "truthOccupancy": 0}
