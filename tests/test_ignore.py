"""Ignore zones: learned from boxes that stay put through a whole clip, and the boxes they drop."""

from lab.detectors import Detection, IgnoreZones
import json

from lab.detectors.ignore import boxes_from_json, boxes_to_json, learn

LAMP = Detection("person", 0.45, 600, 100, 700, 400)


def person(x, y, score=0.8):
    return Detection("person", score, x, y, x + 80, y + 200)


def test_a_box_that_stays_put_through_the_clip_becomes_a_zone():
    # The lamp turns up in 40% of frames, spread through the clip; a shopper walks across.
    frames = [
        {"cam": ([LAMP] if t % 5 < 2 else []) + [person(10 + 5 * t, 300)]}
        for t in range(100)
    ]
    zones = learn(frames)
    (z,) = zones.for_camera("cam")
    assert (z.x1, z.y1, z.x2, z.y2) == (600, 100, 700, 400)
    assert z.share == 0.4 and z.score == 0.45
    assert zones.to_json()["cameras"]["cam"][0]["share"] == 0.4


def test_a_shopper_standing_still_for_part_of_the_clip_is_not_a_zone():
    # Browsing a shelf for the first half, then gone: steady, but not through the whole clip.
    frames = [{"cam": [person(200, 200)] if t < 50 else []} for t in range(100)]
    assert learn(frames).for_camera("cam") == []


def test_a_rare_static_box_is_not_a_zone():
    frames = [{"cam": [LAMP] if t % 10 == 0 else []} for t in range(100)]
    assert learn(frames).for_camera("cam") == []


def test_split_drops_matching_person_boxes_and_keeps_the_rest():
    zones = learn([{"cam": [LAMP]} for _ in range(20)])
    near = Detection("person", 0.5, 605, 110, 705, 395)  # the lamp again, a little off
    passer = Detection(
        "person", 0.9, 660, 100, 760, 400
    )  # someone walking past, half over it
    bag = Detection("bag", 0.6, 605, 110, 705, 395)
    kept, dropped = zones.split("cam", [near, passer, bag])
    assert dropped == [near] and kept == [passer, bag]
    assert zones.split("other-cam", [near]) == ([near], [])


def test_zones_round_trip_through_their_file(tmp_path):
    zones = learn([{"cam": [LAMP]} for _ in range(20)])
    back = IgnoreZones.load(zones.save(tmp_path / "z" / "ignore.json"))
    assert (
        back.cameras == zones.cameras
        and back.drop_iou == zones.drop_iou
        and "Learned from 20 frames" in back.note
    )


def test_spots_that_fall_short_are_kept_as_near_misses():
    # The lamp in 20% of frames, every part of the clip: busy, but under the 25% bar.
    frames = [{"cam": [LAMP] if t % 5 == 0 else []} for t in range(100)]
    zones = learn(frames)
    assert zones.for_camera("cam") == []
    (miss,) = zones.near_misses["cam"]
    assert miss["box"] == [600, 100, 700, 400] and miss["share"] == 0.2 and miss["partShares"] == [0.2] * 4
    assert learn(frames, min_share=0.15).for_camera("cam")


def test_saved_boxes_learn_the_same_zones():
    frames = [{"cam": [LAMP, person(10 + 5 * t, 300)]} for t in range(20)]
    again = boxes_from_json(json.loads(json.dumps(boxes_to_json(frames))))
    assert again == frames and learn(again).cameras == learn(frames).cameras
