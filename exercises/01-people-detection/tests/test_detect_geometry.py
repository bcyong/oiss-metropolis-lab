"""The Perceive camera model port, the dataset reader and the lab-tracking store layout."""

from datetime import datetime

import numpy as np
import pytest

from people_detection.geometry import Pose, lift, point_in_polygon, quat_rotate
from people_detection.perceive import Scenario
from people_detection.store import FloorFrame, layout_record
from lab.oiss import check

import perceive_fixture as fx


@pytest.fixture
def scenario(tmp_path):
    return Scenario(fx.write(tmp_path / "perceive"), fx.CASE)


def test_lift_matches_multiview_monomial_order():
    x, y = 2.0, 3.0
    assert lift(x, y, k=2).tolist() == [x * x, x * y, y * y, x, y, 1.0]
    assert len(lift(x, y)) == 45 and lift(x, y)[-1] == 1.0


def test_quaternions_are_stored_xyzw_and_compose_like_multiview():
    q = (0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4))  # 90 degrees about z
    assert quat_rotate(q, np.array([1.0, 0, 0])) == pytest.approx([0, 1, 0], abs=1e-12)
    a = Pose((1.0, 0, 0), q)
    b = Pose((0, 0, 5.0), (0, 0, 0, 1))
    assert a.then(b).apply(np.array([1.0, 0, 0])) == pytest.approx(b.apply(a.apply(np.array([1.0, 0, 0]))))


def test_pixels_cast_to_the_floor_and_project_back(scenario):
    cam = scenario.cameras[0]
    assert cam.rays(np.array([[fx.W / 2, fx.H / 2]]))[0] == pytest.approx([0, 0, -1])
    world = np.array([[0.4, 2.6, 0.9]])
    px = cam.project(world)
    assert px[0] == pytest.approx(fx.pixel(fx.CAMS[cam.name], 0.4, 2.6, 0.9), abs=1e-3)
    assert cam.to_floor(px, 0.9)[0] == pytest.approx(world[0, :2], abs=1e-6)
    assert np.isnan(cam.to_floor(px, 5.0)).all()  # above the camera: the ray never gets there


def test_ground_truth_cells_become_world_meters(scenario):
    gt = scenario.ground_truth
    assert gt.fps == pytest.approx(fx.FPS) and len(gt.tracks) == 2
    assert gt.at(0) == pytest.approx(np.array([[-0.5, 2.0]]), abs=0.051)
    assert len(gt.at(15)) == 2


def test_layout_is_valid_oiss_with_cameras_from_the_calibration(scenario):
    rec = layout_record(scenario, datetime.fromisoformat("2026-11-17T08:00:00-08:00"))
    check(rec)
    data = rec["data"]
    assert data["store"]["floor"] == {"width": 7.0, "depth": 6.0, "units": "m"}
    cam = data["cameras"][0]
    assert cam["id"] == "c0000001-v1"
    assert cam["position"] == {"x": 2.0, "y": 3.0, "z": 3.0}  # world (0, 2) less the area's corner (-2, -1)
    assert cam["pitch"] == -90.0 and cam["covers"] == ["sales-floor"]
    assert cam["hfov"] == pytest.approx(2 * np.degrees(np.arctan((fx.W / 2) / fx.FOCAL)), abs=0.2)


def test_floor_frame_and_polygons():
    f = FloorFrame.from_bounds((-2, -1, 5, 5))
    assert f.to_plan(np.array([-2.0, -1.0]))[0].tolist() == [0.0, 0.0]
    assert f.contains(np.array([[1, 1], [8, 1], [np.nan, 0]])).tolist() == [True, False, False]
    assert point_in_polygon(1, 1, [(0, 0), (2, 0), (2, 2), (0, 2)])
    assert not point_in_polygon(3, 1, [(0, 0), (2, 0), (2, 2), (0, 2)])
