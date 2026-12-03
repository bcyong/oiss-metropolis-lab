"""Exercise 7 without a GPU: DeepStream's messages are made up from the lab's two-camera test
scene with a blob finder in place of PeopleNet, so CI checks the configs, the pipelines gpu.py
would launch, the message reader, the adapter and the report."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from deepstream_oiss import gpu, paths
from deepstream_oiss.__main__ import main
from deepstream_oiss.adapter import adapt
from deepstream_oiss.configs import ModelFiles, msgconv_config, nvinfer_config, read_ini
from deepstream_oiss.match import Match, save_reference
from deepstream_oiss.payloads import messages, parse_object, read
from deepstream_oiss.report import markdown, summary

import lab.perceive.synthetic as fx
from lab.oiss import check
from lab.perceive.dataset import Scenario

START = datetime.fromisoformat("2026-11-17T09:00:00-08:00")
MODEL = {"name": "PeopleNet", "version": "deployable_quantized_onnx_v2.6.3"}


@pytest.fixture
def scenario(tmp_path):
    return Scenario(fx.write(tmp_path / "perceive"), fx.CASE)


def blobs(scenario):
    """Each camera's blob boxes per frame, with a track id that follows the nearest box."""
    det = fx.BlobDetector()
    out = {c.name: {} for c in scenario.cameras}
    last: dict[str, list] = {c.name: [] for c in scenario.cameras}
    next_id = {c.name: 1 for c in scenario.cameras}
    for frame_no, images in scenario.frames():
        for name, image in images.items():
            boxes, _ = det.infer(image)
            tracked = []
            for b in boxes:
                cx, cy = b.center
                prev = min(last[name], key=lambda t: abs(t[1].center[0] - cx) + abs(t[1].center[1] - cy), default=None)
                if prev is not None and abs(prev[1].center[0] - cx) + abs(prev[1].center[1] - cy) < 80:
                    tid = prev[0]
                else:
                    tid, next_id[name] = next_id[name], next_id[name] + 1
                tracked.append((tid, b))
            last[name] = tracked
            out[name][frame_no] = tracked
    return out


def write_payloads(folder: Path, scenario, tracked: bool, scale_x: float = 1.0, together: bool = False) -> None:
    """Minimal-schema messages as nvmsgconv writes them: one per frame, or all in one file."""
    for cam, frames in blobs(scenario).items():
        d = folder / "payloads" / ("track" if tracked else "detect") / scenario.name / cam
        d.mkdir(parents=True)
        msgs = []
        for frame_no, boxes in frames.items():
            objs = [
                f"{tid if tracked else 18446744073709551615}|{b.x1 * scale_x:.2f}|{b.y1:.2f}|{b.x2 * scale_x:.2f}|{b.y2:.2f}|Person"
                for tid, b in boxes
            ]
            msgs.append({"version": "4.0", "id": str(frame_no), "@timestamp": "2026-12-01T00:00:00.000Z",
                         "sensorId": cam.lower(), "objects": objs})
        if together:
            (d / "payloads.txt").write_text("\n".join(json.dumps(m) for m in msgs))
        else:
            for m in msgs:
                (d / f"payload_{m['id']}.json").write_text(json.dumps(m))


# ---------------------------------------------------------------- messages


def test_object_strings_read_with_and_without_tracks_and_scores():
    b = parse_object("19|1056.27|657.234|1110.12|751.874|stand")
    assert (b.track, b.label, b.x1, b.y2, b.score) == (19, "stand", 1056.27, 751.874, None)
    assert parse_object("18446744073709551615|1|2|3|4|Person").track is None
    assert parse_object("-1|1|2|3|4|person").track is None
    assert parse_object("7|1|2|3|4|person|#|0.83").score == pytest.approx(0.83)
    with pytest.raises(ValueError):
        parse_object("7|1|2|3")


def test_files_may_hold_one_message_several_or_a_list():
    one = {"id": "1", "objects": []}
    assert messages(json.dumps(one)) == [one]
    assert messages(json.dumps(one) + "\n" + json.dumps(one)) == [one, one]
    assert messages(json.dumps([one, one])) == [one, one]


def test_boxes_in_stereo_frame_pixels_are_scaled_to_the_left_sensor(scenario, tmp_path):
    write_payloads(tmp_path, scenario, tracked=False, scale_x=2.0, together=True)
    cam = next(iter(fx.CAMS))
    found = read(tmp_path / "payloads" / "detect" / scenario.name / cam)
    assert found.scaled and found.messages == fx.FRAMES
    assert max(b.x2 for bs in found.frames.values() for b in bs) <= fx.W


# ---------------------------------------------------------------- the adapter, end to end


def test_adapt_writes_valid_zone_metrics_and_one_path_per_shopper(scenario, tmp_path):
    folder = tmp_path / "out" / "deepstream"
    write_payloads(folder, scenario, tracked=False)
    write_payloads(folder, scenario, tracked=True, together=True)
    (folder / "gpu.json").write_text(json.dumps({"gpu": "NVIDIA L4", "driver": "595.58.03", "deepstream": "9.2.0"}))
    (result,) = adapt([scenario], folder, tmp_path / "out", START, model=MODEL, salt="test", log=lambda *_: None)

    day = tmp_path / "out" / "oiss" / "lab-tracking" / "2026-11-17"
    (zm,) = [json.loads(x) for x in (day / "zone-metrics.jsonl").read_text().splitlines()]
    check(zm)
    # the same counts exercise 1 gets from the same boxes: a walker throughout, a second person from frame 10
    assert zm["data"]["metrics"]["avgOccupancy"] == pytest.approx(1.67, abs=0.01)
    assert zm["data"]["metrics"]["peakOccupancy"] == 2
    assert "confidence" not in zm["data"]  # the stock messages carry no score
    prov = zm["data"]["provenance"]
    assert prov["system"] == "NVIDIA DeepStream 9.2.0"
    assert prov["adapter"]["name"].endswith("deepstream adapter")
    assert prov["sourceKind"] == "people_counting" and prov["synthetic"] is True

    sp = [json.loads(x) for x in (day / "shopper-paths.jsonl").read_text().splitlines()]
    for rec in sp:
        check(rec)
        assert rec["data"]["objectClass"] == "Human" and len(rec["data"]["points"]) >= 2
        assert rec["data"]["provenance"]["sourceKind"] == "shopper_tracking"
    # the walker crosses from camera 1 to camera 2: two camera tracks, one shopper
    assert result.camera_tracks == 3
    assert len(sp) == 2 and [r["id"] for r in sp] == ["sp-20261117-0001", "sp-20261117-0002"]
    assert result.passes["detect"]["rejectedCount"] == 0


def test_tracks_seen_together_join_but_one_cameras_two_tracks_never_do():
    pts = {}
    for f in range(20):
        pts[f] = [
            paths.TrackPoint("A", 1, 1.0 + f * 0.01, 1.0, False),
            paths.TrackPoint("B", 5, 1.1 + f * 0.01, 1.0, False),
            paths.TrackPoint("A", 2, 1.3, 1.0, False),  # a second person beside the first, same camera
        ]
    shoppers = paths.join(pts)
    groups = sorted(sorted(s.tracks) for s in shoppers)
    assert len(groups) == 2
    assert all(len({cam for cam, _ in g}) == len(g) for g in groups)  # no shopper holds two of A's tracks


def test_match_and_summary_report_the_headline_figures(scenario, tmp_path):
    folder = tmp_path / "out" / "deepstream"
    write_payloads(folder, scenario, tracked=False)
    # the reference finds the same boxes, so the two agree fully
    ref = {cam: {f: [b for _, b in boxes] for f, boxes in frames.items() if f % 5 == 0} for cam, frames in blobs(scenario).items()}
    save_reference(tmp_path / "out" / "reference" / f"{scenario.name}.json", ref, {"provider": "cpu", "stride": 5, "msPerImage": 9.5})
    results = adapt([scenario], folder, tmp_path / "out", START, model=MODEL,
                    reference_dir=tmp_path / "out" / "reference", log=lambda *_: None)
    assert results[0].match["f1"] == 1.0 and results[0].match["floorCountMAE"] == 0.0
    bench = {"cameraFps": 15.0, "runs": [
        {"streams": 6, "framesPerSecond": 900.0, "perStream": 150.0, "realTime": True, "tracker": "config_tracker_NvDCF_perf.yml"},
        {"streams": 96, "framesPerSecond": 1200.0, "perStream": 12.5, "realTime": False},
    ]}
    s = summary(results, {"model": {"name": "PeopleNet", "precision": "int8"}}, {"gpu": "NVIDIA L4", "driver": "595.58.03", "deepstream": "9.2.0"}, bench, [])
    assert s["streams"] == 6 and s["framesPerSecond"] == 900.0 and s["agreement"]["f1"] == 1.0
    text = markdown(s)
    assert "NVIDIA L4" in text and "6 camera streams" in text and "100.0% of person boxes agree" in text


def test_match_pairs_boxes_one_to_one():
    from lab.detectors.boxes import Detection

    m = Match()
    a = Detection("person", 1, 0, 0, 10, 10)
    m.add([a, a], [Detection("person", 1, 1, 1, 10, 10)])
    assert (m.matched, m.recall, m.precision) == (1, 1.0, 0.5)


def test_command_line_adapt_writes_the_summary(scenario, tmp_path):
    out = tmp_path / "out"
    write_payloads(out / "deepstream", scenario, tracked=True)
    assert main(["adapt", fx.CASE, "--data", str(scenario.root), "--out", str(out)]) == 0
    assert (out / "reports" / "summary.md").exists()
    assert {p.name for p in out.iterdir()} >= {"oiss", "reports", "deepstream"}


# ---------------------------------------------------------------- configs and pipelines


def model_files(tmp_path, own: str | None) -> ModelFiles:
    m = tmp_path / "models" / "peoplenet"
    m.mkdir(parents=True)
    onnx = m / "resnet34_peoplenet_int8.onnx"
    onnx.write_bytes(b"")
    calib = m / "resnet34_peoplenet_int8.txt"
    calib.write_text("TRT-calibration")
    config = None
    if own:
        config = m / "nvinfer_config.txt"
        config.write_text(own)
    return ModelFiles(onnx, None, calib, config)


def test_nvinfer_config_takes_the_models_own_values_and_points_at_its_files(tmp_path):
    files = model_files(tmp_path, "[property]\noutput-blob-names=output_bbox/BiasAdd:0;output_cov/Sigmoid:0\nnet-scale-factor=0.00392\nbatch-size=16\ngpu-id=3\n")
    configs = tmp_path / "out" / "configs"
    configs.mkdir(parents=True)
    text = nvinfer_config(files, configs, "int8")
    path = configs / "nvinfer.txt"
    path.write_text(text)
    ini = read_ini(path)
    prop = ini["property"]
    assert prop["output-blob-names"] == "output_bbox/BiasAdd:0;output_cov/Sigmoid:0"
    assert prop["net-scale-factor"] == "0.00392"
    assert prop["batch-size"] == "1" and prop["gpu-id"] == "0"  # run settings stay this exercise's
    assert prop["network-mode"] == "1" and (configs / prop["int8-calib-file"]).resolve() == files.calibration.resolve()
    assert (configs / prop["onnx-file"]).resolve() == files.onnx.resolve()
    assert prop["model-engine-file"].endswith("resnet34_peoplenet_int8.onnx_b1_gpu0_int8.engine")
    assert ini["class-attrs-all"]["pre-cluster-threshold"] == "0.4"

    batch = gpu.nvinfer_for_batch(path, 12)
    prop12 = read_ini(batch)["property"]
    assert prop12["batch-size"] == "12" and prop12["model-engine-file"].endswith("_b12_gpu0_int8.engine")


def test_int8_needs_the_calibration_file(tmp_path):
    files = model_files(tmp_path, "[property]\noutput-blob-names=a;b\n")
    with pytest.raises(ValueError):
        nvinfer_config(ModelFiles(files.onnx, None, None, files.own_config), tmp_path, "int8")
    assert "network-mode=2" in nvinfer_config(ModelFiles(files.onnx, None, None, files.own_config), tmp_path, "fp16")


def test_msgconv_config_names_the_camera():
    ini = msgconv_config(["C0001025_v1"])
    assert "[sensor0]" in ini and "id=c0001025-v1" in ini


def test_pipelines_crop_the_left_sensor_and_batch_every_stream(tmp_path):
    args = gpu.pipeline(["file:///a.mp4", "file:///b.mp4"], (896, 672), Path("/c/nvinfer.txt"),
                        tracker=Path("/t.yml"), msgconv=Path("/c/msgconv.txt"), payload_dir=Path("/p"))
    text = " ".join(args)
    assert args[:2] == ["gst-launch-1.0", "-e"]
    assert text.count("nvvideoconvert src-crop=0:0:896:672") == 2
    assert "m.sink_0" in text and "m.sink_1" in text and "batch-size=2" in text
    assert "nvtracker" in text and "payload-type=1 msg2p-newapi=1 frame-interval=1 debug-payload-dir=/p" in text
    bench = " ".join(gpu.pipeline(["file:///a.mp4"], (896, 672), Path("/n.txt"), loop=True, fps_sink=True))
    assert "file-loop=true" in bench and "fpsdisplaysink" in bench and "nvmsgconv" not in bench


def test_frame_rates_are_read_from_gst_launch_output():
    out = "last-message = rendered: 10, dropped: 0, current: 40.1, average: 39.50\n" \
          "last-message = rendered: 52, dropped: 0, current: 42.0, average: 41.25\nExecution ended after 0:00:12.500000000\n"
    assert gpu.last_average(out) == 41.25
    assert gpu.elapsed(out) == pytest.approx(12.5)
    assert gpu.last_average("nothing") is None


def test_prepare_writes_configs_and_a_plan_gpu_py_can_run(scenario, tmp_path, monkeypatch):
    import lab.detectors.models as models

    monkeypatch.setattr(models, "MODELS_DIR", tmp_path / "models")
    files = model_files(tmp_path, "[property]\noutput-blob-names=output_bbox/BiasAdd:0;output_cov/Sigmoid:0\n")
    (files.onnx.parent / "labels.txt").write_text("person\nbag\nface\n")
    out = tmp_path / "out"
    assert main(["prepare", fx.CASE, "--data", str(scenario.root), "--out", str(out)]) == 0
    plan_path = out / "deepstream" / "plan.json"
    plan = json.loads(plan_path.read_text())
    assert plan["model"]["precision"] == "int8" and plan["sensor"] == [fx.W, fx.H]
    (case,) = plan["scenarios"]
    assert [c["name"] for c in case["cameras"]] == list(fx.CAMS) and case["cameras"][0]["frames"] == fx.FRAMES
    assert (out / "deepstream" / "configs" / "labels.txt").read_text().startswith("person")
    loaded = gpu.load_plan(plan_path)
    assert Path(loaded["_dir"]) / loaded["nvinfer"] == out / "deepstream" / "configs" / "nvinfer.txt"
