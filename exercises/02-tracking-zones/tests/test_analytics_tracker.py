"""ByteTrack on floor points and image boxes."""

import numpy as np

from tracking_zones.tracker import TrackerParams, box_tracker, boxes_to_measurements, floor_tracker

FPS = 15.0


def walk(tracker, frames):
    """frames: list of [(x, y, score), ...]. Returns {frame: {track id: (x, y)}}."""
    seen = {}
    for f, dets in enumerate(frames):
        xy = np.array([[x, y] for x, y, _ in dets]).reshape(-1, 2)
        outs = tracker.update(f, xy, np.array([s for *_, s in dets]))
        seen[f] = {o.track_id: tuple(o.measurement) for o in outs}
    return seen


def test_two_shoppers_passing_close_keep_their_ids():
    n = 45
    a = [(0.5 + 3 * t / n, 1.0 + 0.3 * t / n, 0.9) for t in range(n)]  # walks east
    b = [(3.5 - 3 * t / n, 1.6 - 0.3 * t / n, 0.8) for t in range(n)]  # walks west, passing 0.3 m away
    seen = walk(floor_tracker(FPS), [[p, q] for p, q in zip(a, b)])
    first, last = seen[0], seen[n - 1]
    assert len(first) == 2 and set(first) == set(last)
    east = min(first, key=lambda k: first[k][0])
    assert last[east][0] > 3.0  # the one who started west ended east


def test_low_score_detections_extend_a_track_but_never_start_one():
    frames = [[(1.0 + 0.05 * f, 1.0, 0.9)] for f in range(10)]
    frames += [[(1.5 + 0.05 * f, 1.0, 0.3), (4.0, 4.0, 0.3)] for f in range(10)]  # half hidden, plus a weak false alarm
    tracker = floor_tracker(FPS)
    seen = walk(tracker, frames)
    assert all(list(seen[f]) == [1] for f in range(20))
    assert [t.id for t in tracker.all_tracks()] == [1]


def test_a_track_coasts_through_a_short_gap_and_a_lone_false_alarm_never_confirms():
    frames = [[(1.0 + 0.06 * f, 2.0, 0.9)] for f in range(10)]
    frames += [[] for _ in range(6)]  # nobody sees them for 0.4 s
    frames += [[(1.0 + 0.06 * (f + 16), 2.0, 0.9)] for f in range(10)]
    frames[3] = frames[3] + [(5.0, 5.0, 0.95)]  # one frame of something at the far wall
    tracker = floor_tracker(FPS)
    seen = walk(tracker, frames)
    assert set(seen[25]) == {1}
    assert [t.id for t in tracker.all_tracks()] == [1]
    assert tracker.all_tracks()[0].frames[0] == 0


def test_a_new_shopper_is_counted_from_their_first_frame_once_confirmed():
    frames = [[(1.0, 1.0, 0.9)] for _ in range(3)] + [[(1.0, 1.0, 0.9), (4.0, 1.0, 0.9)] for _ in range(5)]
    tracker = floor_tracker(FPS, TrackerParams(min_hits=3))
    seen = walk(tracker, frames)
    assert set(seen[3]) == {1} and set(seen[5]) == {1, 2}
    second = tracker.all_tracks()[1]
    assert second.frames[:3] == [3, 4, 5]


def test_box_tracker_follows_a_box_by_iou():
    tracker = box_tracker()
    ids = []
    for f in range(10):
        box = np.array([[100 + 4 * f, 50, 160 + 4 * f, 200]], float)
        outs = tracker.update(f, boxes_to_measurements(box), np.array([0.8]))
        ids.append([o.track_id for o in outs])
    assert ids[0] == [1] and ids[-1] == [1]
