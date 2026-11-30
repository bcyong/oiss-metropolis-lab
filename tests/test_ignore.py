"""Ignore zones: learned from boxes that stay put through a whole clip, and the boxes they drop."""

import json

from lab.detectors import Detection, IgnoreZones
from lab.detectors.ignore import (
    boxes_from_json,
    boxes_to_json,
    learn,
    parse_zone,
    with_drawn,
)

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
    assert (
        miss["box"] == [600, 100, 700, 400]
        and miss["share"] == 0.2
        and miss["partShares"] == [0.2] * 4
    )
    assert learn(frames, min_share=0.15).for_camera("cam")


def test_saved_boxes_learn_the_same_zones():
    frames = [{"cam": [LAMP, person(10 + 5 * t, 300)]} for t in range(20)]
    again = boxes_from_json(json.loads(json.dumps(boxes_to_json(frames))))
    assert again == frames and learn(again).cameras == learn(frames).cameras


def test_a_flickering_lamp_seen_in_every_quarter_becomes_a_zone():
    # Like the site03 lamp: near the threshold, so 40%, 4%, 12% and 68% of each quarter.
    shown = set(range(10)) | {30} | set(range(50, 53)) | set(range(75, 92))
    frames = [{"cam": [LAMP] if t in shown else []} for t in range(100)]
    (z,) = learn(frames).for_camera("cam")
    assert z.share == 0.31 and z.source == "learned"
    # A shopper standing still through the first two quarters, then walking off, is not one.
    still = [{"cam": [person(200, 200)] if t < 45 else []} for t in range(100)]
    assert learn(still).for_camera("cam") == []


def test_zones_drawn_by_hand_join_the_learned_ones(tmp_path):
    cam, z = parse_zone("C0001053_v5:714,63,894,356")
    assert cam == "C0001053_v5" and (z.x1, z.y1, z.x2, z.y2, z.source) == (
        714,
        63,
        894,
        356,
        "drawn",
    )
    zones = with_drawn(learn([{"cam": [LAMP]} for _ in range(8)]), [(cam, z)])
    back = IgnoreZones.load(zones.save(tmp_path / "ignore.json"))
    assert (
        back.for_camera(cam) == [z]
        and len(back.for_camera("cam")) == 1
        and "1 zone drawn by hand" in back.note
    )
    kept, dropped = back.split(cam, [Detection("person", 0.48, 720, 70, 890, 350)])
    assert kept == [] and len(dropped) == 1
    flicker = learn(
        [
            {cam: [Detection("person", 0.48, 714, 63, 894, 356)] if t % 5 == 0 else []}
            for t in range(100)
        ]
    )
    assert (
        flicker.near_misses[cam]
        and not with_drawn(flicker, [(cam, z)]).near_misses[cam]
    )
    for bad in ("C0001053_v5", "C0001053_v5:1,2,3", "C0001053_v5:10,10,5,20"):
        try:
            parse_zone(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
