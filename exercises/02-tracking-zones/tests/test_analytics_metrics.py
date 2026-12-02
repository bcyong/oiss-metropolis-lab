"""Zone KPIs from hand-made floor tracks: traffic, occupancy, dwell, queue length and wait."""

from datetime import datetime

import numpy as np
import pytest

from tracking_zones.metrics import Path, ZoneAnalytics, resample
from tracking_zones.zones import Line, StoreZones, inside
from lab.oiss import check

FPS = 10.0
START = datetime.fromisoformat("2026-11-17T09:00:00-08:00")


def box(x0, y0, x1, y1):
    return [{"x": x0, "y": y0}, {"x": x1, "y": y0}, {"x": x1, "y": y1}, {"x": x0, "y": y1}]


def store(**extra):
    root = {
        "zones": [
            {"id": "entrance", "name": "Entrance", "kind": "entrance", "polygon": box(0, 0, 4, 2)},
            {"id": "aisle-01", "name": "Aisle 1", "kind": "aisle", "polygon": box(0, 2, 4, 8)},
            {"id": "front-end", "name": "Front end", "kind": "front_end", "polygon": box(4, 0, 8, 4)},
        ],
        **extra,
    }
    return StoreZones.from_json(root)


def path(id, start, points, step=1):
    """A straight walk through (x, y) waypoints, one frame per `step`, 10 frames per meter."""
    pts = []
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(round(np.hypot(b[0] - a[0], b[1] - a[1]) * 10)))
        pts += [np.array(a) + (np.array(b) - a) * k / n for k in range(n)]
    pts.append(np.array(points[-1], float))
    frames = start + np.arange(len(pts)) * step
    return Path(id, frames, np.array(pts))


def stand(id, start, xy, frames):
    return Path(id, np.arange(start, start + frames), np.tile(np.array(xy, float), (frames, 1)), np.full(frames, 0.8))


def test_line_crossings_have_a_direction():
    line = Line("door", "entrance", (0, 1), (4, 1))  # walking from (0, 1) to (4, 1), in is north
    i, o = line.crossings(np.array([[1, 0], [1, 0.9], [1, 1.2], [1, 3], [1, 0.5]]))
    assert list(i) == [1] and list(o) == [3]
    i, o = line.crossings(np.array([[5, 0], [5, 2]]))  # past the end of the door: no crossing
    assert len(i) == 0 and len(o) == 0


def test_inside_matches_the_even_odd_rule():
    poly = np.array([(0, 0), (4, 0), (4, 4), (2, 2), (0, 4)])  # notched at the top
    assert list(inside(poly, np.array([[1, 1], [2, 3], [3.5, 3.2], [5, 1], [np.nan, 1]]))) == [True, False, True, False, False]


def test_resample_fills_short_gaps_only():
    p = Path(1, np.array([0, 2, 10]), np.array([[0, 0], [2, 0], [10, 0]], float), np.array([0.5, 0.6, 0.7]))
    present, xy, score = resample(p, np.arange(12), max_gap=3)
    assert list(present) == [True, True, True] + [False] * 7 + [True, False]
    assert xy[1, 0] == pytest.approx(1.0) and score[1] == pytest.approx(0.5)


def test_traffic_counts_the_door_line_and_zone_entries():
    # A door on the south wall: drawn west to east, the store (north) is on its left.
    zones = store(lines=[{"id": "door", "zone": "entrance", "from": {"x": 0, "y": 0.5}, "to": {"x": 4, "y": 0.5}}])
    walkers = [
        path(1, 0, [(1, 0.1), (1, 5)]),  # comes in the door and up aisle 1
        path(2, 0, [(2, 0.1), (2, 1.5), (2, 0.1)]),  # comes in, turns round, leaves
        path(3, 0, [(3, 5), (3, 6)]),  # already in the aisle at the first frame
        path(4, 20, [(6, 3), (6, 2)]),  # first seen at the front end later on
    ]
    za = ZoneAnalytics(zones, np.arange(0, 60), START, FPS, walkers)
    (start, end, idx), = za.windows()
    m = {z: za.window_metrics(idx, z)[0] for z in ("entrance", "aisle-01", "front-end")}
    assert m["entrance"]["traffic"] == 2  # two came in the door; the exit isn't traffic
    assert za.exits["entrance"].sum() == 1
    assert m["aisle-01"]["traffic"] == 1  # walker 1; walker 3 was already there
    assert m["front-end"]["traffic"] == 1  # walker 4 walked in from out of view


def test_occupancy_and_dwell_follow_the_simulator_definition():
    zones = store()
    people = [stand(1, 0, (1, 5), 50), stand(2, 0, (2, 5), 100)]  # 5 s and 10 s in aisle 1
    za = ZoneAnalytics(zones, np.arange(100), START, FPS, people)
    (_, _, idx), = za.windows()
    m, conf = za.window_metrics(idx, "aisle-01")
    assert m["avgOccupancy"] == pytest.approx(1.5)
    assert m["peakOccupancy"] == 2
    assert m["avgDwellSeconds"] == pytest.approx(7.5)  # 15 person-seconds over 2 shoppers
    assert conf == pytest.approx(0.8)
    assert "avgDwellSeconds" not in za.window_metrics(idx, "entrance")[0]
    assert "queueLength" not in m


def test_queue_length_and_wait_to_the_service_area():
    zones = store(queues=[{"zone": "front-end", "service": box(7, 0, 8, 4), "minSeconds": 3}])
    # Shopper 1 is first seen at frame 10 inside the front end, waits at x=5, then steps up
    # to the register (x >= 7), which they reach at frame 222: a 21.2 s wait.
    stay = [(5.0, 2.0)] * 200
    xs = [(4.5 - 0.1 * k, 2.0) for k in range(5, 0, -1)] + stay + [(5 + 0.25 * k, 2.0) for k in range(1, 11)]
    p1 = Path(1, np.arange(10, 10 + len(xs)), np.array(xs))
    p2 = stand(2, 100, (5.5, 3.0), 300)  # joins at frame 100 and is still in line at the end
    p3 = Path(3, np.arange(150, 160), np.array([(4.5 + 0.15 * k, 1.0) for k in range(10)]))  # walks through
    za = ZoneAnalytics(zones, np.arange(400), START, FPS, [p1, p2, p3])
    (_, _, idx), = za.windows()
    m, _ = za.window_metrics(idx, "front-end")
    assert m["queueLength"] == 1  # shopper 2; shopper 1 was served, shopper 3 didn't stop
    assert m["avgWaitSeconds"] == pytest.approx(21.2, abs=0.05)
    assert not za.in_line["front-end"][1, 129] and za.in_line["front-end"][1, 131]  # in line after 3 s


def test_wait_without_a_service_area_is_the_time_in_line():
    zones = store(queues=[{"zone": "front-end", "minSeconds": 2}])
    p = Path(1, np.arange(10, 120), np.array([(3.5, 2.0)] * 5 + [(5.0, 2.0)] * 100 + [(3.5, 2.0)] * 5))
    za = ZoneAnalytics(zones, np.arange(130), START, FPS, [p])
    (_, _, idx), = za.windows()
    assert za.window_metrics(idx, "front-end")[0]["avgWaitSeconds"] == pytest.approx(9.9, abs=0.2)


def test_records_are_valid_oiss_and_follow_clock_windows():
    zones = store(queues=[{"zone": "front-end", "minSeconds": 2}])
    start = datetime.fromisoformat("2026-11-17T09:00:40-08:00")
    za = ZoneAnalytics(zones, np.arange(0, 400, 2), start, FPS, [stand(1, 0, (5, 2), 400), stand(2, 50, (1, 5), 300)])
    recs = za.records(model={"name": "PeopleNet", "version": "x"}, scenario="900")
    assert [r["data"]["window"]["start"][11:19] for r in recs] == ["09:00:40"] * 3 + ["09:01:00"] * 3
    for r in recs:
        check(r)
        assert r["oissprivacy"] == "aggregate"
        assert r["data"]["provenance"]["sourceKind"] == "shopper_tracking"
        # No track ids get out: the measurements say nothing about one shopper.
        assert "track" not in str({k: v for k, v in r["data"].items() if k != "provenance"})
    fe = [r for r in recs if r["subject"] == "front-end"]
    assert fe[0]["data"]["metrics"]["queueLength"] == 1


def test_zones_file_errors_name_the_problem():
    with pytest.raises(ValueError, match="checkout"):
        store(queues=[{"zone": "checkout"}])
