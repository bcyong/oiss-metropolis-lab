# Exercise 2: Tracking, zones and queue analytics

Turn people detections into the numbers a store manager acts on: how many shoppers came
in, how long they stayed in each zone, and how long the checkout line is and how long people wait in it.
They go out as OISS `ZoneMetric` records, the same records the OISS demo's people-counting feed (Vendor C)
sends, built here from public footage and scored against its ground truth.

```text
store camera video (Perceive multiview retail tracking)
  -> NVIDIA PeopleNet Transformer v2 person boxes per camera, saved so reruns skip the model
  -> each box cast to the floor and merged across overlapping cameras
  -> ByteTrack on the floor plan: Kalman filter, two-stage matching, one anonymous id per shopper
  -> zones and the entrance line, drawn once in floor meters
  -> per zone and minute: traffic, occupancy, dwell, and for a checkout line its length and wait
  -> ZoneMetric per zone per minute, in an OISS store day, and optionally on MQTT
```

In Metropolis terms this is the tracker (DeepStream's `nvtracker`) and the analytics stage after it
(`nvdsanalytics` regions of interest, line crossing and overcrowding, and the Occupancy Analytics and
Occupancy Heatmap workflows), with results handed to a message broker the way `nvmsgbroker` does. The
difference is the message: each one is an OISS CloudEvent instead of DeepStream's own schema.

Track ids never leave the lab. `ZoneMetric` carries counts and averages only, and OISS has no field for one
shopper in it. The ids stay in the MCAP recording on your own disk.

## What you'll learn

- **Multi-object tracking:** ByteTrack's two-stage matching, where low-confidence detections may extend a
  track but never start one, a constant-velocity Kalman filter, and the Hungarian algorithm
  (`tracking_zones/tracker.py`, `kalman.py`, `assignment.py`, all in numpy).
- **Tracking on the floor, not in the image:** the cameras' views are merged first, so one shopper keeps
  one id as they walk from camera to camera. The same tracker also runs on image boxes by IoU, which the
  recording uses to label each camera's view.
- **Retail KPIs from tracks:** traffic by an entrance line or zone entries, occupancy, dwell, queue length
  and wait, defined the way people-counting vendors and the OISS simulator define them
  (`tracking_zones/metrics.py`).
- **Scoring:** MOTA, MOTP and IDF1 for the tracker, and the error of each KPI against the same KPI computed
  from the ground-truth tracks, so a difference is down to perception, not to a definition.
- **Why Metropolis puts a message bus between perception and analytics:** the records go to MQTT as
  CloudEvents, and anything that reads OISS can subscribe (`tracking_zones/mqtt.py`).

## Setup on your Mac

Run every command from the repo's top folder. Downloads go to its `data/` and `models/` and output to
`out/`, which every exercise shares, so if you've already run exercise 1 the fetches below find their
files in place and skip them.

```sh
git fetch origin
git checkout exercise-2-tracking-zones
git submodule update --init
uv sync
uv run pytest
uv run python -m lab.perceive.fetch
uv run python -m lab.detectors.fetch peoplenet-transformer
uv run --with onnx python -m lab.detectors portable peoplenet-transformer
```

The first fetch downloads Perceive testcases 006 and 007 from site 3 with their calibration to
`data/perceive/`, with no sign-in. The second downloads PeopleNet Transformer v2 from NVIDIA's NGC catalog
to `models/peoplenet-transformer/`, and `portable` rewrites its TensorRT attention layers once so ONNX
Runtime and Core ML can run it. Exercise 1's README has more on all three, including what to do if NGC
turns the script away. Read the model's license on its NGC page before you use it.

## 1. Draw the zones

The lab can't see the site until you download it, so you draw the zones. Start from a picture of the floor
with every ground-truth track on it:

```sh
uv run python -m tracking_zones plan 006_site03_tracks 007_site03_sparse_tracks
```

It writes `out/plan/<scene>.png` and prints the scene key, the floor size and where the zones file goes. In
the picture, gray lines are where shoppers walked, green dots where a track began and red dots where it
ended. Doorways show up as clusters of green and red at the edge of the tracked area. Cameras are the
triangles. The floor is in meters with the origin at the southwest corner, x east and y north, as OISS
requires.

If there's no zones file yet, `plan` also writes a starter, `out/plan/<scene>.zones.json`, with an entrance,
two aisles and a front end. Its positions are placeholders. Move them to match the picture and copy it to
this exercise's `zones/<scene>.zones.json`. The file has three parts:

- **`zones`:** StoreLayout zones (`id`, `name`, `kind`, `polygon`), exactly as they go into OISS.
  In the same form as exercise 1's zones files.
- **`lines`:** an entrance line for a zone. That zone's traffic then counts shoppers crossing the line into
  the store, instead of shoppers stepping into its polygon. Walking from `from` to `to`, the store is on
  your left.
- **`queues`:** turns a zone into a checkout line. Someone in the zone, outside the `service` polygon (where
  a cashier serves), who has been there `minSeconds` is in line. Their wait runs until they reach the
  service area, or until they leave the zone when there isn't one.

Run `plan` again to check the zones on the picture. Commit the zones file if you want it kept.

## 2. Run it on the ground truth first

```sh
uv run python -m tracking_zones run 006_site03_tracks 007_site03_sparse_tracks --truth
```

This uses the dataset's own tracks in place of detection and tracking, so it needs no model and runs in
seconds. It shows what the KPIs are when tracking is perfect, and whether the zones are where you meant
them. Output goes to `out/analytics-truth/`.

## 3. Run it on PeopleNet Transformer v2

A short run first:

```sh
uv run python -m tracking_zones run 007_site03_sparse_tracks --model peoplenet-transformer --provider coreml --limit 60 --mcap out/analytics-short.mcap
```

Then both testcases in full:

```sh
uv run python -m tracking_zones run 006_site03_tracks 007_site03_sparse_tracks --model peoplenet-transformer --provider coreml --mcap out/analytics.mcap
```

The transformer on Core ML is the setting exercise 1 found best on these cameras, so name both: the
command line's own default is still the original PeopleNet on the CPU. A box within 1% of the frame's edge
holds only part of a person, so it joins the nearest whole one rather than counting as someone else.

The first full run is slow, since every camera's frame goes through the model. The boxes
are saved to `out/cache/`, so every later run with the same testcases, model, `--threshold`, `--stride` and
`--limit` skips the model and takes seconds: change the zones or the tracker and run again. `--no-cache` runs the model anyway.

Output goes to `out/analytics-peoplenet-transformer/`:

- `lab-tracking/2026-11-17/`: the OISS store day, `store-layout.json` plus `zone-metrics.jsonl`.
- `reports/<testcase>-peoplenet-transformer.md`: the tracking score and the KPI error table against ground truth.
- `reports/<testcase>-peoplenet-transformer-heatmap.png`: seconds of presence per 25 cm floor cell.

Every record is validated as it's written. To check again:

```sh
uv run oiss-validate out/analytics-peoplenet-transformer/lab-tracking/2026-11-17/store-layout.json out/analytics-peoplenet-transformer/lab-tracking/2026-11-17/*.jsonl
```

## See it in Foxglove

Open `out/analytics.mcap` in Foxglove.

- **3D panel, display frame `floor`:** `/floor/scene` has the zones, the entrance line in red and each
  tracked shopper as a cylinder with its id. Shoppers in a checkout line turn amber. Turn on `/floor/truth`
  for the ground-truth shoppers as gray spheres, and `/floor/heatmap` for the heatmap building up.
- **Image panel per camera:** `/<camera>/image` with `/<camera>/tracks` (boxes labeled Human and the track
  id) and `/<camera>/zones` (the zones projected into that camera through its calibration).
- **Plot panel:** `/analytics/zones` has each zone's occupancy, traffic so far and queue length every frame,
  for example `/analytics/zones.front-end.queueLength`.
- **Raw Messages:** `/oiss/zone_metrics` has each ZoneMetric record at its window's end.

## Read the score

Each report has two tables:

- **Tracking:** MOTA (misses, false positives and identity switches against ground-truth points), MOTP
  (mean position error of the matches, in meters) and IDF1 (how much of each true shopper's time is
  covered by one consistent id). A match is within 0.75 m on the floor. IDF1 is the one to watch for dwell
  and wait times, since a swapped id splits one visit into two.
- **KPIs:** each window's traffic, occupancy, dwell and queue numbers as lab / truth, and the mean absolute
  error of each over all windows and zones. That table is what a retailer would ask a people-counting
  vendor for before staffing a front end on its numbers.

## Publish to MQTT

```sh
brew install mosquitto
mosquitto -v
```

In a second terminal, `mosquitto_sub -t 'oiss/#' -v`, and in a third:

```sh
uv run python -m tracking_zones run 006_site03_tracks --mqtt localhost:1883
```

Each record arrives on `oiss/lab-tracking/ZoneMetric/<zone>` as a whole CloudEvent in JSON, the CloudEvents
MQTT binding's structured mode, which is the only mode MQTT 3.1.1 allows.

## Things to try

1. **Tracker settings.** `--gate` is how far in meters a shopper may move between frames and keep their
   track (default 1.0), and `--max-lost` how many seconds a track coasts unseen (default 2). Watch IDF1 and
   the dwell error as you change them. With the boxes cached, each run takes seconds.
2. **A busier site.** Site 6 has 8 cameras: `uv run python -m lab.perceive.fetch 011_site06_standing`,
   then `plan` and `run` on it. One store day holds one scene, so run it with its own `--out`.
3. **Fewer frames.** `--stride 3` runs at 5 fps. Tracking gets harder as shoppers move further between
   frames; see how far the KPIs drift.
4. **Low-score boxes.** ByteTrack's second pass uses boxes scored between 0.1 and 0.5 to keep a
   partly hidden shopper's track going, but the transformer's own cut-off is 0.5, so by default none reach
   it. Try `--threshold 0.2` and watch IDF1.
5. **Camera corrections.** If exercise 1's `align` command saved a correction for a testcase, pass it with
   `--offsets out/peoplenet-transformer/offsets/<testcase>.json`. It's off unless you do.
6. **The original PeopleNet.** `uv run python -m lab.detectors.fetch peoplenet`, then `--model peoplenet`.

## What's not checked yet

The code was built and tested without the dataset or the model, on the lab's made-up two-camera
test store (`lab/perceive/synthetic.py`) and on hand-made tracks. These need your first run:

- **The zones.** They depend on the site, which only `plan` shows. The starter file's positions are
  placeholders.
- **A checkout line.** Perceive's sites are stores and showrooms, and I couldn't see whether any has a
  checkout or service counter in view. Draw a queue zone wherever people stand and wait. If none fits, the
  queue numbers belong on exercise 3's SmartSpaces retail scene: the analytics take any set of floor tracks,
  so they run there once exercise 3 reads it.
- **Tracker settings on real footage.** The defaults (1 m gate, 2 s coasting, 3 hits to confirm, 0.5 and 0.1
  score thresholds) are ByteTrack's, moved to the floor. Ceiling views and merged cameras may want others.
- **Ground-truth timing:** the true tracks are read as starting at the first video frame.
- **Gaps.** A gap of up to 1 second (15 frames) in a track is filled with a straight line, on both the lab's
  and the true tracks. A shopper seen again after a longer gap in the same zone isn't counted as entering
  twice, but their dwell for the gap is lost.
- **MQTT** was tested against a fake broker in the tests, not against mosquitto.
- **The OISS demo** still opens only its own built-in day, so a lab day can't be opened in it yet.

## Data and model credits

- Perceive multiview retail tracking dataset, CC BY-NC 4.0, for non-commercial research and education. It
  asks that no one try to identify the people or places shown.
- NVIDIA PeopleNet from the NGC catalog, NVIDIA Open Model License.
- ByteTrack: Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022.
  CLEAR MOT: Bernardin and Stiefelhagen, 2008. IDF1: Ristani et al., 2016.
