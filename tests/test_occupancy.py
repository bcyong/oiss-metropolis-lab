"""Floor points merged across cameras, and zone counts rolled into clock-aligned windows."""

from datetime import datetime

import pytest

from lab.oiss import check
from lab.detectors.boxes import Detection
from lab.perceive.occupancy import FloorPoint, OccupancySeries, cut_off, merge_views


def test_a_person_seen_by_two_cameras_counts_once():
    a = ("a", 1.0, 1.0, 0.9)
    b = ("b", 1.3, 1.1, 0.6)
    c = ("a", 1.2, 1.0, 0.8)  # same camera as a: a second person, not a second view
    merged = sorted(merge_views([a, b, c]), key=lambda p: p.cameras)
    assert [p.cameras for p in merged] == [("a",), ("a", "b")]
    assert merged[1].x == pytest.approx(
        (1.2 * 0.8 + 1.3 * 0.6) / 1.4
    )  # b joins the nearer group


def test_a_box_cut_off_by_the_frame_edge_joins_a_nearby_person_without_moving_them():
    whole = ("1053", 2.0, 2.0, 0.6)
    cut = (
        "1025",
        2.9,
        2.2,
        0.9,
        True,
    )  # half out of frame: placed 0.9 m off, but scores higher
    (person,) = merge_views([whole, cut])
    assert person.cameras == ("1025", "1053")
    assert (person.x, person.y) == (2.0, 2.0)
    assert person.score == 0.9


def test_a_cut_off_box_with_nobody_near_still_counts():
    people = merge_views([("a", 1.0, 1.0, 0.9, False), ("b", 5.0, 5.0, 0.7, True)])
    assert sorted(p.cameras for p in people) == [("a",), ("b",)]


def test_cut_off_means_touching_the_frame_edge():
    size = (896, 672)
    assert cut_off(Detection("person", 0.9, 0.0, 300, 120, 600), size)
    assert cut_off(Detection("person", 0.9, 700, 300, 895, 600), size)
    assert not cut_off(Detection("person", 0.9, 100, 100, 300, 400), size)


def test_windows_follow_the_clock():
    zones = [
        {
            "id": "z",
            "polygon": [
                {"x": 0, "y": 0},
                {"x": 9, "y": 0},
                {"x": 9, "y": 9},
                {"x": 0, "y": 9},
            ],
        }
    ]
    series = OccupancySeries(
        zones, datetime.fromisoformat("2026-11-17T09:00:30-08:00"), 1.0
    )
    for f in range(90):
        series.add(f, [FloorPoint(1, 1, 0.5, ("a",))] * (2 if f >= 30 else 1))
    recs = series.records(model={"name": "m", "version": "1"}, scenario="900")
    assert [r["data"]["window"]["start"][11:19] for r in recs] == [
        "09:00:30",
        "09:01:00",
    ]
    assert [r["data"]["metrics"]["peakOccupancy"] for r in recs] == [1, 2]
    for r in recs:
        check(r)


def test_a_box_a_few_pixels_in_from_the_edge_is_still_cut_off():
    # A detector may stop a half-visible shopper's box a few pixels short of the border.
    size = (1920, 1080)
    assert cut_off(Detection("person", 0.86, 9.0, 200, 260, 800), size)
    assert not cut_off(Detection("person", 0.86, 40.0, 200, 260, 800), size)
    assert not cut_off(Detection("person", 0.86, 9.0, 200, 260, 800), size, edge=4)


def test_shorter_windows_split_the_clip_on_the_clock():
    zones = [{"id": "z", "polygon": [{"x": 0, "y": 0}, {"x": 9, "y": 0}, {"x": 9, "y": 9}, {"x": 0, "y": 9}]}]
    series = OccupancySeries(zones, datetime.fromisoformat("2026-11-17T09:00:00-08:00"), 1.0, window=10)
    for f in range(27):
        series.add(f, [FloorPoint(1, 1, 0.5, ("a",))] * (1 + f // 10))
    recs = series.records(model={"name": "m", "version": "1"}, scenario="900")
    assert [(r["data"]["window"]["start"][11:19], r["data"]["window"]["end"][11:19]) for r in recs] == [
        ("09:00:00", "09:00:10"),
        ("09:00:10", "09:00:20"),
        ("09:00:20", "09:00:27"),
    ]
    assert [r["data"]["metrics"]["peakOccupancy"] for r in recs] == [1, 2, 3]
    assert len({r["id"] for r in recs}) == 3
    for r in recs:
        check(r)


def test_a_window_must_divide_an_hour():
    import pytest

    from lab.perceive.occupancy import check_window

    assert check_window(15) == 15
    for bad in (0, 7, 70, -10):
        with pytest.raises(ValueError):
            check_window(bad)


def test_windows_still_take_minutes():
    zones = [{"id": "z", "polygon": [{"x": 0, "y": 0}, {"x": 9, "y": 0}, {"x": 9, "y": 9}, {"x": 0, "y": 9}]}]
    series = OccupancySeries(zones, datetime.fromisoformat("2026-11-17T09:00:00-08:00"), 1.0, window=10)
    for f in range(130):
        series.add(f, [])
    assert len(series.windows()) == 13
    assert len(series.windows(1)) == len(series.windows(seconds=60)) == 3
