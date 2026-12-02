"""Exercise 3 on a made-up SmartSpaces-style scene: no dataset, model or GPU needed."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from lab.oiss import check
from mtmc import detections as det
from mtmc.__main__ import main
from mtmc.appearance import ColorHistogram, ReIDNet, preprocess
from mtmc.fusion import GlobalTrack, Settings, make_piece, pair_cost
from mtmc.geometry import apply_homography, pose_from_homography, pose_from_projection
from mtmc.hota import hota
from mtmc.pipeline import Options, run, write
from mtmc.smartspaces import load_scene, read_truth
from mtmc.store import Floor, path_records
from mtmc.tracker import track

import smartspaces_fixture as fx

START = datetime.fromisoformat("2026-11-17T09:00:00-08:00")


@pytest.fixture(scope="module")
def scene_dir(tmp_path_factory):
    return fx.build(tmp_path_factory.mktemp("smartspaces"), video_seconds=2)


@pytest.fixture(scope="module")
def scene(scene_dir):
    return load_scene(scene_dir)


# geometry and calibration


@pytest.mark.parametrize("cid", sorted(fx.CAMERAS))
def test_pose_from_projection_and_homography(cid):
    pos, yaw, pitch, hfov = fx.true_pose(cid)
    P = fx.projection(*fx.CAMERAS[cid])
    for pose in (pose_from_projection(P, (fx.W, fx.H)), pose_from_homography(P[:, [0, 1, 3]], (fx.W, fx.H))):
        assert np.allclose(pose.position, pos, atol=1e-6)
        assert pose.yaw == pytest.approx(yaw, abs=1e-6)
        assert pose.pitch == pytest.approx(pitch, abs=1e-6)
        assert pose.hfov == pytest.approx(hfov, abs=1e-6)


def test_homography_round_trip():
    P = fx.projection(*fx.CAMERAS[101])
    Hw = P[:, [0, 1, 3]]
    floor = np.array([[2.0, 3.0], [7.5, 1.0], [10.0, 6.0]])
    assert np.allclose(apply_homography(np.linalg.inv(Hw), apply_homography(Hw, floor)), floor)


def test_scene_reader_finds_which_way_each_homography_maps(scene):
    assert [c.id for c in scene.cameras] == [101, 102, 103]
    notes = {c.id: c.calibration_note for c in scene.cameras}
    assert notes[101].startswith("homography, world to image")
    assert notes[102].startswith("homography, image to world")  # stored the other way round
    assert notes[103].startswith("homography, world to image")
    for c in scene.cameras:
        assert c.residual_m < 0.05  # foot points land within 5 cm of the ground truth
        assert c.oiss_id == f"cam-{c.id:04d}"


def test_truth_columns_and_camera_filter(scene_dir):
    all_rows = read_truth(scene_dir / "ground_truth.txt")
    one = read_truth(scene_dir / "ground_truth.txt", {102})
    assert all_rows.shape[1] == 9 and set(one[:, 0]) == {102}
    assert 0 < len(one) < len(all_rows)
    assert all_rows[:, 2].min() == 0  # frames count from 0


def test_load_only_some_cameras(scene_dir):
    s = load_scene(scene_dir, [101, 103])
    assert [c.id for c in s.cameras] == [101, 103]
    assert set(s.truth[:, 0].astype(int)) == {101, 103}
    with pytest.raises(FileNotFoundError):
        load_scene(scene_dir, [999])


# per-camera tracking


def test_oracle_boxes_drop_identity_and_are_repeatable(scene):
    a = det.from_truth(scene.truth, 101, seed=1)
    b = det.from_truth(scene.truth, 101, seed=1)
    assert a.keys() == b.keys() and all(np.array_equal(a[f], b[f]) for f in a)
    assert all(v.shape[1] == 5 for v in a.values())  # x, y, w, h, score: no person id


def test_detections_from_jsonl(tmp_path):
    path = tmp_path / "boxes.jsonl"
    lines = [
        {"camera": 101, "frame": 0, "box": [10, 20, 30, 60], "score": 0.9},
        {"camera": "camera_0101", "frame": 1, "box": [12, 20, 30, 60], "score": 0.8},
        {"camera": 102, "frame": 0, "box": [10, 20, 30, 60], "score": 0.9},
        {"camera": 101, "frame": 2, "box": [14, 20, 30, 60], "score": 0.1},
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    boxes = det.from_jsonl(path, 101)
    assert sorted(boxes) == [0, 1] and boxes[1][0, 0] == 12


def test_tracker_keeps_one_id_per_walker(scene):
    tracklets = track(103, det.from_truth(scene.truth, 103, dropout=0.0, jitter=0.0))
    people = len(np.unique(scene.truth[scene.truth[:, 0] == 103, 1]))
    assert people <= len(tracklets) <= people + 2


# cross-camera fusion


def test_pair_cost_gates_on_floor_distance():
    from mtmc.tracker import Tracklet

    frames = list(range(30))
    a = Tracklet(1, 1, frames, [np.zeros(4)] * 30)
    b = Tracklet(2, 1, frames, [np.zeros(4)] * 30)
    here = np.tile([[3.0, 4.0]], (30, 1))
    assert pair_cost(make_piece(a, here), make_piece(b, here + [0.2, 0]), Settings()) < 0.3
    assert pair_cost(make_piece(a, here), make_piece(b, here + [3.0, 0]), Settings()) is None
    c = Tracklet(1, 2, frames, [np.zeros(4)] * 30)  # the same camera can't see one person twice at once
    assert pair_cost(make_piece(a, here), make_piece(c, here), Settings()) is None


def test_fusion_beats_single_camera_tracklets(scene):
    result = run(scene, Options(start=START, salt="test"), None)
    assert len(result.tracks) == 5
    assert all(len(t.cameras) >= 2 for t in result.tracks)
    assert result.after.hota > 0.9
    assert result.after.hota > result.before.hota + 0.3  # each camera alone counts people again
    summary = result.summary()
    assert summary["people_tracked"] == 5 and summary["hota_fused"]["gt_ids"] == 5


def test_color_appearance_on_rendered_video(scene):
    result = run(scene, Options(start=START, seconds=2, salt="test"), ColorHistogram())
    assert all(p.embedding is not None for p in result.pieces)
    by_person = {}
    for t in result.tracks:
        for p in t.pieces:
            by_person.setdefault(t.id, []).append(p.embedding)
    same = [float(v[0] @ v[1]) for v in by_person.values() if len(v) > 1]
    ids = sorted(by_person)
    other = [float(by_person[i][0] @ by_person[j][0]) for i in ids for j in ids if i < j]
    assert min(same) > max(other)
    assert result.after.hota > 0.9


def test_reid_wrapper_pads_a_fixed_batch():
    class Tensor:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    class FakeSession:
        def get_inputs(self):
            return [Tensor("input", [4, 3, 256, 128])]

        def get_outputs(self):
            return [Tensor("fc_pred", [4, 256])]

        def run(self, names, feeds):
            x = feeds["input"]
            assert x.shape == (4, 3, 256, 128) and x.dtype == np.float32
            return [x.reshape(4, -1)[:, :256] + 1.0]

    net = ReIDNet(session=FakeSession())
    crops = [np.full((200, 80, 3), v, np.uint8) for v in (0, 60, 120, 180, 240, 30)]
    out = net.embed(crops)
    assert out.shape == (6, 256)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)


def test_preprocess_matches_reidentificationnet_input():
    x = preprocess([np.zeros((300, 100, 3), np.uint8)])
    assert x.shape == (1, 3, 256, 128)
    assert np.allclose(x[0, :, 0, 0], (0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225]), atol=1e-6)


# HOTA


def _walk(pid, frames, xy=(0.0, 0.0)):
    return np.array([[f, pid, xy[0] + 0.1 * f, xy[1]] for f in frames], float)


def test_hota_perfect_and_empty():
    gt = np.vstack([_walk(1, range(10)), _walk(2, range(10), (5, 5))])
    s = hota(gt, gt)
    assert (s.hota, s.deta, s.assa, s.loca) == pytest.approx((1, 1, 1, 1))
    assert hota(gt, np.zeros((0, 4))).hota == 0


def test_hota_id_switch_halves_association():
    gt = _walk(1, range(10))
    pred = gt.copy()
    pred[5:, 1] = 2
    s = hota(gt, pred)
    assert s.deta == pytest.approx(1.0)
    assert s.assa == pytest.approx(0.5)
    assert s.hota == pytest.approx(math.sqrt(0.5))


def test_hota_one_meter_off_is_half_similar():
    gt = _walk(1, range(10))
    pred = gt + [0, 0, 1.0, 0]  # similarity 0.5: matched at 10 of the 19 thresholds
    s = hota(gt, pred)
    assert s.deta == pytest.approx(10 / 19)
    assert s.hota == pytest.approx(10 / 19)


# OISS output


def test_paths_rotate_every_15_minutes():
    frames = np.arange(0, 20 * 60 * 30, 30)  # 20 minutes, once a second
    xy = np.column_stack([np.linspace(1, 9, len(frames)), np.full(len(frames), 2.0)])
    t = GlobalTrack(1, [], frames, xy, np.ones(len(frames), int), 0.8)
    records = path_records([t], Floor(0, 0, 10, 5), START, 30.0, {"name": "x", "version": "1"}, salt="s")
    assert len(records) == 2
    assert records[0]["subject"] != records[1]["subject"]
    assert records[0]["data"]["idValidUntil"] == (START + timedelta(minutes=15)).isoformat()
    for r in records:
        check(r)
        assert r["oissprivacy"] == "anonymous_path"
        assert set(r["data"]) == {"window", "location", "objectClass", "idValidUntil", "points", "confidence", "provenance"}


def test_path_ids_depend_on_the_salt():
    frames = np.arange(0, 300, 30)
    t = GlobalTrack(1, [], frames, np.ones((len(frames), 2)), np.ones(len(frames), int), 0.8)
    a = path_records([t], Floor(0, 0, 5, 5), START, 30.0, {"name": "x", "version": "1"}, salt="a")
    b = path_records([t], Floor(0, 0, 5, 5), START, 30.0, {"name": "x", "version": "1"}, salt="b")
    assert a[0]["subject"] != b[0]["subject"]


def test_store_day_is_valid_oiss(scene, tmp_path):
    opts = Options(start=START, salt="test")
    result = run(scene, opts, None)
    files = write(result, opts, tmp_path)
    day = files["day"]
    layout = json.loads((day / "store-layout.json").read_text())
    check(layout)
    assert [c["id"] for c in layout["data"]["cameras"]] == ["cam-0101", "cam-0102", "cam-0103"]
    paths = [json.loads(line) for line in (day / "shopper-paths.jsonl").read_text().splitlines()]
    assert len(paths) == 5
    floor = layout["data"]["store"]["floor"]
    for r in paths:
        check(r)
        assert r["data"]["provenance"]["synthetic"] is True
        assert all(0 <= p["x"] <= floor["width"] and 0 <= p["y"] <= floor["depth"] for p in r["data"]["points"])
    assert files["floor"].exists()
    pred = (files["aicity"]).read_text().splitlines()
    assert pred and len(pred[0].split()) == 9
    assert json.loads((files["aicity"].parent / "scene_2_camera_id.json").read_text())[0]["camera_ids"] == [101, 102, 103]


def test_command_line(scene_dir, tmp_path, capsys):
    assert main(["scene", str(scene_dir)]) == 0
    assert "median foot-point error" in capsys.readouterr().out
    code = main(["run", str(scene_dir), "--appearance", "none", "--out", str(tmp_path), "--salt", "t", "--stride", "2"])
    assert code == 0
    out = capsys.readouterr().out
    assert "fused:" in out and "HOTA" in out
    assert f"output: {tmp_path}" in out
    assert (tmp_path / "oiss" / "lab-smartspaces" / "2026-11-17" / "shopper-paths.jsonl").exists()
    assert (tmp_path / "oiss" / "index.json").exists()
    for name in ("scene_900.md", "scene_900.json", "scene_900-floor-plan.png"):
        assert (tmp_path / "reports" / name).exists()
    assert (tmp_path / "aicity" / "scene_900" / "pred.txt").exists()
    assert not (tmp_path / "mcap").exists()


def test_mcap_recording(scene_dir, tmp_path):
    code = main(["run", str(scene_dir), "--appearance", "color", "--seconds", "2", "--out", str(tmp_path),
                 "--salt", "t", "--mcap"])
    assert code == 0
    data = (tmp_path / "mcap" / "scene_900.mcap").read_bytes()
    assert data[:8] == b"\x89MCAP0\r\n"
    for topic in (b"/cam-0101/image", b"/cam-0101/people", b"/floor/people", b"/floor/plan", b"/floor/counts",
                  b"/oiss/shopper_paths"):
        assert topic in data
    layout = json.loads((tmp_path / "mcap" / "scene_900.layout.json").read_text())
    assert set(layout) == {"configById", "globalVariables", "userNodes", "playbackConfig", "layout"}
    panels = layout["configById"]
    assert panels["Image!cam0"]["imageMode"]["imageTopic"] == "/cam-0101/image"
    assert panels["3D!floor"]["topics"]["/floor/people"]["visible"]
    assert panels["RawMessages!paths"]["topicPath"] == "/oiss/shopper_paths"

    def leaves(node):
        return [node] if isinstance(node, str) else leaves(node["first"]) + leaves(node["second"])

    assert sorted(leaves(layout["layout"])) == sorted(panels)


def test_mcap_to_a_folder(scene_dir, tmp_path):
    folder = tmp_path / "recordings"
    code = main(["run", str(scene_dir), "--appearance", "none", "--seconds", "1", "--out", str(tmp_path / "run"),
                 "--salt", "t", "--mcap", str(folder)])
    assert code == 0
    assert (folder / "scene_900.mcap").exists() and (folder / "scene_900.layout.json").exists()
