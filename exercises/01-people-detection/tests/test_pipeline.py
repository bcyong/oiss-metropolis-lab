"""Exercise 1 end to end on a made-up two-camera testcase, with a blob finder in place of
PeopleNet, so CI checks the path from video to valid OISS ZoneMetric records without the
dataset or the model."""

import json
from datetime import datetime

import pytest

import lab.perceive.synthetic as fx
from lab.oiss import check
from lab.perceive.dataset import Scenario
from lab.detectors import Detection, IgnoreZones
from lab.detectors.ignore import learn_from_frames
from people_detection.pipeline import floor_message, recording_path, run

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
    mcap = out / "mcap"
    results = run([scenario], fx.BlobDetector(), out, START, mcap=mcap, zones_dir=tmp_path / "no-zones", log=lambda *_: None)
    (result,) = results
    assert result.frames == fx.FRAMES and len(result.latency_ms) == 2 * fx.FRAMES

    # everything in one folder: oiss/ for the store day, reports/ for scores, mcap/ for recordings
    assert {p.name for p in out.iterdir()} == {"oiss", "reports", "mcap"}
    day = out / "oiss" / "lab-tracking" / "2026-11-17"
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
    assert (out / "reports" / f"{fx.CASE}.md").read_text().startswith("#")
    recording = mcap / f"{fx.CASE}.mcap"
    assert recording_path(mcap, fx.CASE) == recording
    assert recording.stat().st_size > 10_000

    layout = json.loads((mcap / f"{fx.CASE}.layout.json").read_text())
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
    assert msg["cameras"] == [{"camera": "c1", "boxes": 1, "ignored": 0, "onFloor": 1}, {"camera": "c2", "boxes": 0, "ignored": 0, "onFloor": 0}]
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
    points = [("a", 1.1, 1.0, 0.9, False), ("b", 1.1, 1.0, 0.9, True), ("c", 6.5, 5.0, 0.9, False)]
    s.add(zones, [FloorPoint(1.1, 1.0, 0.9, ("a", "b")), FloorPoint(6.5, 5.0, 0.9, ("c",))], truth, points=points)
    out = s.summary()
    assert out["byCamera"] == {
        "a": {"matched": 1, "unmatched": 0, "atEdge": 0},
        "b": {"matched": 1, "unmatched": 0, "atEdge": 1},
        "c": {"matched": 0, "unmatched": 1, "atEdge": 0},
    }
    assert out["unmatchedNearestTruthM"] == 1.5 and out["precision"] == 0.5 and out["recall"] == 0.5
    assert "| c | 0 | 1 | 0 |" in markdown("x", "m", out)
    assert "| b | 1 | 0 | 1 |" in markdown("x", "m", out)


class WithLamp:
    """The blob finder, plus a person box on a lamp in one camera that never moves."""

    def __init__(self, inner):
        self.inner = inner
        self.spec = inner.spec
        self.providers = inner.providers

    def infer(self, image):
        dets, ms = self.inner.infer(image)
        if image[0, 0, 0] == LAMP_MARK:
            dets = dets + [Detection("person", 0.45, 5, 5, 40, 60)]
        return dets, ms


LAMP_MARK = 7


def test_ignore_zones_drop_a_lamp_the_detector_calls_a_person(scenario, tmp_path):
    lamp_cam = sorted(fx.CAMS)[0]

    def marked(images):
        out = {}
        for cam, img in images.items():
            img = img.copy()
            img[0, 0, 0] = LAMP_MARK if cam == lamp_cam else 0
            out[cam] = img
        return out

    real = scenario.frames
    scenario.__dict__["frames"] = lambda stride=1, limit=None: ((n, marked(i)) for n, i in real(stride=stride, limit=limit))
    det = WithLamp(fx.BlobDetector())

    (before,) = run([scenario], det, tmp_path / "a", START, zones_dir=tmp_path / "no-zones", log=lambda *_: None)
    assert before.score["precision"] < 1.0

    zones = learn_from_frames(det, (images for _, images in scenario.frames()))
    assert list(zones.cameras) == [lamp_cam]

    mcap = tmp_path / "ignore.mcap"
    (after,) = run([scenario], det, tmp_path / "b", START, mcap=mcap, zones_dir=tmp_path / "no-zones", ignore=zones, log=lambda *_: None)
    assert after.score["precision"] == pytest.approx(1.0) and after.score["recall"] == pytest.approx(1.0)
    assert f'"/{lamp_cam.lower().replace("_", "-")}/ignore"' in (tmp_path / f"ignore-{fx.CASE}.layout.json").read_text()

    msg = floor_message([], [], [], {lamp_cam: []}, None, {lamp_cam: [Detection("person", 0.45, 5, 5, 40, 60)]})
    assert msg["cameras"][0]["ignored"] == 1


def test_ignore_command_learns_again_from_saved_boxes(scenario, tmp_path, capsys):
    from lab.detectors.ignore import boxes_to_json
    from people_detection.__main__ import main

    lamp = Detection("person", 0.45, 5, 5, 40, 60)
    saved = tmp_path / "seen.boxes.json"
    saved.write_text(json.dumps(boxes_to_json([{"C0000001_v1": [lamp] if t % 5 == 0 else []} for t in range(40)])))
    out = tmp_path / "ignore.json"
    args = ["ignore", fx.CASE, "--data", str(scenario.root), "--from-boxes", str(saved), "--out", str(out)]

    assert main(args) == 0
    text = capsys.readouterr().out
    assert "near miss (5, 5) to (40, 60): 20% of frames (20%/20%/20%/20% by quarter), score 0.45" in text
    assert main([*args, "--min-share", "0.15"]) == 0
    assert "zone (5, 5) to (40, 60): 20% of frames" in capsys.readouterr().out
    assert len(IgnoreZones.load(out).for_camera("C0000001_v1")) == 1
    assert main([*args, "--zone", "C0000002_v1:10,20,50,90"]) == 0
    assert "zone (10, 20) to (50, 90): drawn by hand" in capsys.readouterr().out
    assert IgnoreZones.load(out).for_camera("C0000002_v1")[0].source == "drawn"


def test_align_finds_every_camera_in_step(scenario):
    from people_detection.align import align, markdown

    rows = align(scenario, fx.BlobDetector(), frames=20, max_shift=4, log=lambda *_: None)
    assert [r["bestShift"] for r in rows if r["points"]] == [0] * sum(1 for r in rows if r["points"])
    assert all(r["withinAt0"] > 0.8 for r in rows if r["points"])
    assert "| Camera | Points |" in markdown(fx.CASE, "Blob finder", 20, rows)
    assert all(r["spreadM"] < 0.3 for r in rows if r["points"])  # the blob finder's error is small and steady

    from people_detection.align import steps_markdown

    cam = next(r for r in rows if r["points"])
    assert len(cam["steps"]) == cam["points"] and "| Frame |" in steps_markdown(cam)


def test_align_finds_a_camera_running_late(scenario):
    from people_detection.align import align

    late, lag = sorted(c.name for c in scenario.cameras)[0], 12
    frames = scenario.frames

    def delayed(**kw):
        held = []
        for f, images in frames(**kw):
            held.append(images[late])
            yield f, {**images, late: held[max(0, len(held) - 1 - lag)]}

    object.__setattr__(scenario, "frames", delayed)
    rows = {r["camera"]: r for r in align(scenario, fx.BlobDetector(), frames=30, max_shift=14, log=lambda *_: None)}
    assert rows[late]["bestShift"] == -lag  # its frame 20 shows the store as it was at frame 8
    assert rows[late]["medianMAtBest"] < rows[late]["medianMAt0"]


def test_align_learns_a_steady_step_and_the_correction_puts_the_camera_back(scenario, tmp_path):
    from lab.perceive.offsets import FloorOffsets
    from people_detection.align import align, learn_offsets

    off, rest = sorted(c.name for c in scenario.cameras)[0], sorted(c.name for c in scenario.cameras)[1:]
    misplaced = FloorOffsets({off: (1.0, 0.0)})  # as if its recorded pose put everyone 1 m over
    rows = align(scenario, fx.BlobDetector(), frames=20, max_shift=2, offsets=misplaced, log=lambda *_: None)
    learned = learn_offsets(rows, fx.CASE)
    assert set(learned.steps) == {off}
    dx, dy = learned.steps[off]
    assert abs(dx + 1.0) < 0.15 and abs(dy) < 0.15

    path = tmp_path / "offsets.json"
    learned.save(path)
    back = FloorOffsets.load(path)
    assert back.steps == learned.steps and back.learned_from == fx.CASE and all(back.get(c) == (0.0, 0.0) for c in rest)

    fixed = FloorOffsets({off: (1.0 + dx, dy)})
    rows = {r["camera"]: r for r in align(scenario, fx.BlobDetector(), frames=20, max_shift=2, offsets=fixed, log=lambda *_: None)}
    assert rows[off]["medianMAt0"] < 0.2


def test_each_testcase_gets_its_own_recording(scenario, tmp_path):
    import shutil

    again = "901_lab_walk_again"
    shutil.copytree(scenario.folder, scenario.root / "testcases" / again)
    second = Scenario(scenario.root, again)
    mcap = tmp_path / "rec" / "people.mcap"  # a file name still works: people-<testcase>.mcap
    run([scenario, second], fx.BlobDetector(), tmp_path / "out", START, mcap=mcap, zones_dir=tmp_path / "no-zones", log=lambda *_: None)
    files = sorted(p.name for p in mcap.parent.iterdir())
    assert files == [
        f"people-{fx.CASE}.layout.json",
        f"people-{fx.CASE}.mcap",
        f"people-{again}.layout.json",
        f"people-{again}.mcap",
    ]


def test_truth_lists_each_track_and_the_shoppers_on_the_floor(scenario, capsys):
    from people_detection.__main__ import main
    from people_detection.truth import runs, summarize

    assert runs([0, 0, 2, 2, 1]) == [(0, 1, 0), (2, 3, 2), (4, 4, 1)]
    s = summarize(scenario)
    assert len(s["tracks"]) == 2 and s["frames"] == fx.FRAMES
    # one walker from frame 0, a second person from frame 10 (see the store-day test)
    assert s["onFloor"] == [(0, 9, 1), (10, fx.FRAMES - 1, 2)]
    assert main(["truth", fx.CASE, "--data", str(scenario.root)]) == 0
    assert "| 10-29 |" in capsys.readouterr().out


def test_window_sets_how_long_each_zone_metric_covers(scenario, tmp_path):
    out = tmp_path / "out"
    run([scenario], fx.BlobDetector(), out, START, zones_dir=tmp_path / "no-zones", window=1, log=lambda *_: None)
    lines = (out / "oiss" / "lab-tracking" / "2026-11-17" / "zone-metrics.jsonl").read_text().splitlines()
    windows = [json.loads(line)["data"]["window"] for line in lines]
    assert [(w["start"][11:19], w["end"][11:19]) for w in windows] == [("09:00:00", "09:00:01"), ("09:00:01", "09:00:02")]


def test_window_option_refuses_one_that_does_not_divide_an_hour(capsys):
    from people_detection.__main__ import main

    with pytest.raises(SystemExit):
        main(["run", fx.CASE, "--window", "70"])
    assert "divides an hour" in capsys.readouterr().err
