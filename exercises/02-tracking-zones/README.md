# Exercise 2: Tracking, zones and queue analytics

- **Goal:** follow each shopper across the store floor and turn the tracks into the numbers a store manager
  acts on (traffic, dwell time by zone, checkout queue length and wait), published as OISS `ZoneMetric` records.
- **Key technologies:** [NVIDIA PeopleNet Transformer v2](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet_transformer_v2) and [NVIDIA PeopleNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet), TAO pretrained person
  detectors from the NGC catalog, shared with exercise 1.
- **Metropolis counterpart:** DeepStream's `nvtracker`, `nvdsanalytics` and `nvmsgbroker`, and the Occupancy
  Analytics reference workflow, mapped in [What DeepStream would do](#what-deepstream-would-do).
- **Other libraries:** ONNX Runtime (Core ML or CUDA), OpenCV, NumPy for ByteTrack, the Kalman filter and the
  Hungarian matcher, the Foxglove SDK for MCAP recordings, an MQTT publisher built on the standard library,
  and the OISS validator.

Exercise 1 counts how many people are on the floor. This exercise follows each shopper as they move,
which gives the numbers a store manager acts on: how many shoppers came in, how long they stayed in
each zone, how long the checkout line is and how long people wait in it. It writes them as
[OISS](https://github.com/bcyong/oiss) `ZoneMetric` records, the same records the OISS demo's
people-counting feed (Vendor C) sends. Here they're built from a public dataset of real store video
and scored against that dataset's hand-labeled shopper tracks.

It runs on a Mac or on an NVIDIA GPU, on the same detectors and cameras as exercise 1, with the tracker and the analytics
in plain NumPy. [What DeepStream would do](#what-deepstream-would-do) maps each step to its Metropolis
counterpart.

## What happens

```text
6 ceiling stereo cameras, 15 fps (Perceive multiview retail tracking, store site 3)
  1. detect   PeopleNet Transformer v2 (or PeopleNet) person boxes per camera, as in exercise 1,
              saved so reruns skip the model
  2. place    each box cast to the floor plan and merged across cameras, as in exercise 1
  3. track    ByteTrack on the floor plan: one anonymous ID per shopper while in view
  4. zone     zones, an entrance line and checkout lines, drawn once in floor meters
  5. measure  per zone and minute: traffic, occupancy, dwell, and for a checkout line its length and wait
  6. publish  ZoneMetric per zone per minute, validated and written as an OISS store day, and
              optionally sent to an MQTT broker
  7. score    the tracks and every KPI against the same KPIs from the ground-truth tracks
```

1. **Detect.** The same models, options and settings as exercise 1, from the shared `lab/detectors`.
   PeopleNet Transformer v2 on Core ML or CUDA is the recommended detector, and exercise 1's ignore zones,
   letterboxing and rotations work here too. The boxes for each testcase are saved to `out/02-tracking-zones/cache/`, so
   when you change the zones or the tracker, the next run skips the model and takes seconds.
2. **Place.** Each box becomes a point on the floor plan through its camera's calibration, and points
   from overlapping cameras within 0.6 m merge into one person. A box within 1% of the frame's edge
   holds only part of a person, so it joins the nearest whole one. A camera correction learned by
   exercise 1's `align` command applies only with `--offsets`. All of this is the shared
   `lab/perceive/occupancy.py`, so a person here is the same person exercise 1 counts.
3. **Track.** ByteTrack links each frame's people to the tracks so far
   (`tracking_zones/tracker.py`). A constant-velocity Kalman filter predicts where each shopper will
   be (`kalman.py`), and the Hungarian algorithm pairs predictions with people by floor distance
   (`assignment.py`). High-scoring people are matched first. Low-scoring ones may then extend a track,
   such as a shopper half hidden by a shelf, but never start one. Because the cameras are merged
   first, a shopper keeps one ID as they walk from camera to camera.
4. **Zone.** This exercise's `zones/<scene>.zones.json` holds the zones in OISS `StoreLayout` form, the
   same as exercise 1's zone files, plus an optional entrance line and checkout line
   ([Draw the zones](#3-draw-the-zones)). Without a file, the store has one zone, `sales-floor`.
5. **Measure.** For each zone and each one-minute window (`tracking_zones/metrics.py`):
   - **Traffic:** shoppers who entered the zone. With an entrance line, shoppers who crossed it into
     the store instead.
   - **Occupancy:** the mean and the most shoppers in the zone at once.
   - **Dwell:** time in the zone per shopper who was in it.
   - **Queue length:** for a checkout line, shoppers in line at the end of the window.
   - **Wait:** for a checkout line, the mean time from joining the line to reaching the cashier.

   These are defined the way people-counting vendors and the OISS simulator define them.
6. **Publish.** Each window becomes one `ZoneMetric` record per zone, checked against the OISS schemas
   as it's written and saved as a store day, as in exercise 1. With `--mqtt`, each record also goes to
   an MQTT broker as a CloudEvent (`tracking_zones/mqtt.py`).
7. **Score.** The tracker is scored against the ground-truth tracks with MOTA, MOTP and IDF1, the
   standard multi-object tracking measures. The KPIs are computed the same way from the ground-truth
   tracks and compared window by window, so a difference comes from detection and tracking, not from
   how a KPI is defined.

Track IDs never leave the lab. `ZoneMetric` carries counts and averages only, and OISS has no field
for one shopper in it. The IDs stay only in the optional MCAP recording on your own disk.

## What it writes in OISS

OISS, the Open Intelligent Store Specification, is an open format for what store-intelligence
systems report, so a retailer can pool several vendors' output with its own systems, and any
analytics or agent platform can read it. This exercise plays the part of a store-analytics vendor
with tracking: it reports the same `ZoneMetric` records as exercise 1, with traffic, dwell and the
checkout line added.

Each run writes one OISS store day for the lab's made-up store, `lab-tracking`, under
`out/02-tracking-zones/<model>/oiss/lab-tracking/<date>/`, or `out/02-tracking-zones/truth/oiss/`
for a ground-truth run:

- **`store-layout.json`:** one `StoreLayout` record, the floor plan in meters, with each camera's
  position and the zones from this exercise's zones file.
- **`zone-metrics.jsonl`:** one `ZoneMetric` record per zone per one-minute window, one record per
  line. The other record files in the folder are empty.
- **`manifest.json`:** record counts and file hashes for the day. It's part of the folder layout,
  not an OISS record.

A record for a checkout line looks like this. The numbers are made up:

```json
{
  "specversion": "1.0",
  "id": "zm-store-analytics-front-end-006-090100",
  "source": "urn:oiss:lab-tracking:lab:store-analytics",
  "type": "oiss.ZoneMetric",
  "time": "2026-11-17T09:01:00.000-08:00",
  "subject": "front-end",
  "dataschema": "https://raw.githubusercontent.com/bcyong/oiss/v0.3/schemas/v0.3/zone-metric.schema.json",
  "datacontenttype": "application/json",
  "oissversion": "0.3",
  "oissstore": "lab-tracking",
  "oissprivacy": "aggregate",
  "data": {
    "window": { "start": "2026-11-17T09:00:00.000-08:00", "end": "2026-11-17T09:01:00.000-08:00" },
    "location": { "zone": "front-end" },
    "metrics": {
      "traffic": 4,
      "avgOccupancy": 2.1,
      "peakOccupancy": 3,
      "avgDwellSeconds": 31.6,
      "queueLength": 2,
      "avgWaitSeconds": 18.4
    },
    "confidence": 0.792,
    "provenance": {
      "system": "oiss-metropolis-lab",
      "sourceKind": "shopper_tracking",
      "model": { "name": "PeopleNet Transformer v2", "version": "deployable_v1.0" },
      "synthetic": true
    }
  }
}
```

- **`metrics`:** a zone gets only the metrics that apply to it. Queue length and wait appear only on a
  checkout line, and dwell only when someone was in the zone.
- **`confidence`:** the mean detection score of the shoppers in the zone during the window.
- **`source`:** `store-analytics` for a detector run and `ground-truth-analytics` for a `--truth` run,
  so the two can sit in the same feed without being mistaken for each other.
- **`sourceKind`:** `shopper_tracking`, from OISS 0.3's list of source kinds, so a consumer comparing
  this feed with a people counter's (exercise 1 writes `people_counting`) tells them apart by kind
  rather than by name. A `--truth` run is the same kind of source; its `source` tells it apart.
- **`oissprivacy`, `provenance` and validation:** as in exercise 1. The records hold counts and
  averages only, say which system and model made them, are marked synthetic, and are checked against
  the OISS v0.3 schemas and the day's store layout as they're written.

## Technology used

| Part | What | Where |
|---|---|---|
| Detectors | NVIDIA PeopleNet Transformer v2 and PeopleNet on ONNX Runtime with Core ML or CUDA, shared with exercise 1 | `lab/detectors/` |
| Placing and merging | The camera model and floor merge shared with exercise 1 | `lab/perceive/` |
| Tracking | ByteTrack with a constant-velocity Kalman filter and a Hungarian matcher, in NumPy | `tracking_zones/tracker.py`, `kalman.py`, `assignment.py` |
| Retail KPIs | Traffic, occupancy, dwell, queue length and wait per zone and window | `tracking_zones/metrics.py`, `zones.py` |
| Scoring | CLEAR MOT (MOTA, MOTP) and IDF1 at 0.75 m on the floor, and KPI error against the ground truth | `tracking_zones/mot.py`, `report.py` |
| Output | OISS v0.3 `ZoneMetric` and `StoreLayout` records, checked by the OISS validator | `lab/oiss/` |
| Message bus | MQTT 3.1.1, records as CloudEvents in structured mode, written with the standard library | `tracking_zones/mqtt.py` |
| Review | MCAP recording with a 3D floor view and heatmap, and a Foxglove layout built for each run | `tracking_zones/recording.py`, `lab/recording.py` |
| Tooling | uv for Python and packages, pytest, GitHub Actions CI | repo root |

### What DeepStream would do

On an NVIDIA GPU in a store, Metropolis would run these steps in a DeepStream pipeline and the
services after it:

| Step here | In DeepStream and Metropolis |
|---|---|
| Detection | `nvinfer` on TensorRT, as in exercise 1 |
| ByteTrack on the floor plan | `nvtracker`, which tracks per camera in the image. Following a shopper across cameras on the floor plan is Metropolis's multi-camera tracking, which exercise 3 covers |
| Zones and the entrance line | `nvdsanalytics` regions of interest, line crossing and overcrowding |
| Traffic, occupancy, dwell and the heatmap | The Occupancy Analytics and Occupancy Heatmap reference workflows |
| MQTT | `nvmsgconv` and `nvmsgbroker`. Here each message is an OISS CloudEvent instead of DeepStream's own schema |

## Run it

Every command runs from the repo root, after the setup in the [main README](../../README.md)
(`git clone --recurse-submodules`, then `uv sync`). Downloads go to `data/` and `models/`, output to
`out/`, and git ignores all three. If you've run exercise 1, the downloads are already in place and
the first two steps find them and skip ahead.

### 1. Get the video

```sh
uv run python -m lab.perceive.fetch
```

This downloads testcases `006_site03_tracks` and `007_site03_sparse_tracks` from store site 3, with
their camera calibration, to `data/perceive/`. No sign-in is needed. The dataset is licensed
CC BY-NC 4.0, for non-commercial research and education, and asks that no one try to identify the
people or places shown.

### 2. Get the model and make it portable

```sh
uv run python -m lab.detectors.fetch peoplenet-transformer
uv run --with onnx python -m lab.detectors portable peoplenet-transformer
```

`fetch` downloads PeopleNet Transformer v2 from NGC to `models/peoplenet-transformer/`, and
`portable` rewrites its attention layers once so ONNX Runtime can run it on Core ML, CUDA or the CPU. Exercise 1's
README explains both, including what to do if NGC turns the download away. The model is under the
NVIDIA Open Model License, so read it on the model's NGC page first.

### 3. Draw the zones

The lab can't see the site until you download it, so you draw the zones. Start from a picture of the
floor with every ground-truth track on it:

```sh
uv run python -m tracking_zones plan 006_site03_tracks 007_site03_sparse_tracks
```

It writes `out/02-tracking-zones/plan/<scene>.png` and prints the scene key, the floor size and where the zones file
goes. In the picture, gray lines are where shoppers walked, green dots where a track began and red
dots where it ended. Doorways show up as clusters of green and red at the edge of the tracked area.
Cameras are the triangles. The floor is in meters with the origin at the southwest corner, x east and
y north, as OISS requires.

If there's no zones file yet, `plan` also writes a starter, `out/02-tracking-zones/plan/<scene>.zones.json`, with an
entrance, two aisles and a front end. Its positions are placeholders. Move them to match the picture
and copy it to this exercise's `zones/<scene>.zones.json`. The file has three parts:

- **`zones`:** `StoreLayout` zones (`id`, `name`, `kind`, `polygon`), exactly as they go into OISS,
  in the same form as exercise 1's zone files.
- **`lines`:** an entrance line for a zone. That zone's traffic then counts shoppers crossing the
  line into the store, instead of shoppers stepping into its polygon. Walking from `from` to `to`,
  the store is on your left.
- **`queues`:** turns a zone into a checkout line. Someone in the zone, outside the `service` polygon
  (where a cashier serves), who has been there `minSeconds` is in line. Their wait runs until they
  reach the service area, or until they leave the zone when there isn't one.

Run `plan` again to check the zones on the picture. Commit the zones file if you want it kept.

### 4. Run it on the ground truth

```sh
uv run python -m tracking_zones run 006_site03_tracks 007_site03_sparse_tracks --truth
```

This uses the dataset's own tracks in place of detection and tracking, so it needs no model and runs
in seconds. It shows what the KPIs are when tracking is perfect, and whether the zones are where you
meant them. Output goes to `out/02-tracking-zones/truth/`.

### 5. Run a short check

```sh
uv run python -m tracking_zones run 007_site03_sparse_tracks --model peoplenet-transformer --provider coreml --limit 60 --mcap
```

This runs the first 60 frames of one testcase, six images per frame. It ends with a line giving the
frames, tracks, records, milliseconds per image, MOTA, IDF1 and each KPI's error. On an NVIDIA GPU,
use `--provider cuda`, or `cuda:1` for the second GPU `nvidia-smi` lists; on a GTX 1070 it takes about
370 ms per image.

### 6. Run both testcases in full

```sh
uv run python -m tracking_zones run 006_site03_tracks 007_site03_sparse_tracks --model peoplenet-transformer --provider coreml --mcap
```

Every frame of both clips goes through the model, so the first full run is slow. Later runs with the
same testcases, model, detection options, `--stride` and `--limit` read the saved boxes and take
seconds. `--no-cache` runs the model anyway. As in exercise 1, the two testcases are laid out on one
lab day, 2026-11-17, one after the other from 9:00 AM Pacific. Everything the run writes goes in
one folder per model, as in exercise 1, `out/02-tracking-zones/peoplenet-transformer/`:

```text
out/02-tracking-zones/peoplenet-transformer/
  oiss/                         the OISS data
    index.json                  the store days in this folder
    lab-tracking/2026-11-17/    one store day: store-layout.json, zone-metrics.jsonl, manifest.json
  mcap/                         the Foxglove recordings, one per testcase
    006_site03_tracks.mcap        with 006_site03_tracks.layout.json beside it
    007_site03_sparse_tracks.mcap with 007_site03_sparse_tracks.layout.json beside it
  reports/                      per testcase: <testcase>.md, the tracking score and KPI error
                                table against the ground truth, with .json beside it, and
                                <testcase>-heatmap.png, seconds of presence per 25 cm floor cell
```

Each recording covers only its own clip. `--mcap` with a folder after it records there instead, and
`--out` moves the whole folder. The saved boxes are shared by every model's folder, in
`out/02-tracking-zones/cache/`.

The records were validated as they were written. To check them again with the OISS validator:

```sh
uv run oiss-validate out/02-tracking-zones/peoplenet-transformer/oiss/lab-tracking/2026-11-17/store-layout.json out/02-tracking-zones/peoplenet-transformer/oiss/lab-tracking/2026-11-17/*.jsonl
```

### 7. Look at it in Foxglove

Each testcase has its own recording in `out/02-tracking-zones/peoplenet-transformer/mcap/`, so the
short check in step 5 gives `007_site03_sparse_tracks.mcap` there. Open one in Foxglove. Then import
the layout the run wrote beside it, such as `007_site03_sparse_tracks.layout.json`, from the Layouts
menu (import from file). The run builds the layout from
the cameras and zones in the recording:

- **Cameras:** one image panel per camera. Each tracked person's box is labeled with their track ID
  in a color of its own, the zones are projected into the camera in blue, and the ground truth's
  shoppers are amber circles.
- **Floor:** a 3D view of the floor plan. Each tracked shopper is a cylinder with their ID, and turns
  amber while in a checkout line. The zones are blue, the entrance line red, the ground truth's
  shoppers gray spheres, and the heatmap builds up underneath.
- **People in each zone:** the lab's occupancy against the ground truth's, frame by frame.
- **People in line:** the same for each checkout line, when the zones file has one.
- **ZoneMetric records:** each record at its window's end.

The topics are `/<camera>/image`, `/<camera>/tracks`, `/<camera>/zones`, `/<camera>/ground_truth`,
`/<camera>/ignore` (with `--ignore`), `/floor/scene`, `/floor/truth`, `/floor/heatmap`,
`/analytics/zones` (each zone's occupancy, traffic so far and queue length every frame, with the
ground truth's beside them) and `/oiss/zone_metrics`.

### Main options for `run`

| Option | Default | What it does |
|---|---|---|
| `--model` | `peoplenet` | `peoplenet-transformer` or `peoplenet` |
| `--provider` | `cpu` | `coreml` on a Mac; `cuda`, or `cuda:<gpu>` to pick one, on an NVIDIA GPU |
| `--truth` | off | use the dataset's own tracks instead of a detector and the tracker |
| `--limit N` | whole clip | stop after N frames per testcase |
| `--stride N` | 1 | use every Nth frame |
| `--threshold` | the model's own | person score cut-off (0.5 for the transformer, 0.4 for PeopleNet) |
| `--mcap [FOLDER]` | none | also write a Foxglove recording and its layout per testcase, to `mcap/` in the output folder or the folder given |
| `--out FOLDER` | `out/02-tracking-zones/<model>` | where the run writes everything (`out/02-tracking-zones/truth` with `--truth`) |
| `--ignore PATH` | none | drop boxes in ignore zones learned by exercise 1's `ignore` command |
| `--offsets PATH` | none | move a camera's floor points by a correction learned by exercise 1's `align` command |
| `--gate` | 1.0 | meters a shopper may move between frames and keep their track |
| `--max-lost` | 2 | seconds a track coasts unseen before it ends |
| `--window` | 1 | `ZoneMetric` window in minutes |
| `--mqtt HOST[:PORT]` | none | also publish each record to an MQTT broker |

`--letterbox`, `--rotations`, `--anchor` and `--height` work as in exercise 1.
`uv run python -m tracking_zones --help` lists the commands, and `run --help` lists every option.

## Read the score

Each report has two tables:

- **Tracking:** MOTA (misses, false positives and identity switches against ground-truth points),
  MOTP (mean position error of the matches, in meters) and IDF1 (how much of each true shopper's time
  is covered by one consistent ID). A match is within 0.75 m on the floor, as in exercise 1. IDF1 is
  the one to watch for dwell and wait times, since a swapped ID splits one visit into two.
- **KPIs:** each window's traffic, occupancy, dwell and queue numbers as lab / truth, and the mean
  absolute error of each over all windows and zones. That table is what a retailer would ask a
  people-counting vendor for before staffing a front end on its numbers.

## Publish to MQTT

```sh
brew install mosquitto
mosquitto -v
```

In a second terminal, `mosquitto_sub -t 'oiss/#' -v`, and in a third:

```sh
uv run python -m tracking_zones run 006_site03_tracks --truth --mqtt localhost:1883
```

Each record arrives on `oiss/lab-tracking/ZoneMetric/<zone>` as a whole CloudEvent in JSON, the
CloudEvents MQTT binding's structured mode, which is the only mode MQTT 3.1.1 allows. Anything that
reads OISS can subscribe, which is why Metropolis puts a message bus between perception and
analytics.

## Things to try

1. **Tracker settings.** Change `--gate` and `--max-lost` and watch IDF1 and the dwell error. With the
   boxes saved, each run takes seconds.
2. **Low-score boxes.** ByteTrack's second pass uses people scored between 0.1 and 0.5 to keep a
   partly hidden shopper's track going, but the transformer's own cut-off is 0.5, so by default none
   reach it. Try `--threshold 0.2` and watch IDF1.
3. **Fewer frames.** `--stride 3` runs at 5 fps. Tracking gets harder as shoppers move further
   between frames. See how far the KPIs drift.
4. **Camera corrections.** If exercise 1's `align` command saved a correction for a testcase, pass it
   with `--offsets out/01-people-detection/peoplenet-transformer/offsets/<testcase>.json`.
5. **The original PeopleNet.** Fetch it with `uv run python -m lab.detectors.fetch peoplenet`, then
   run with `--model peoplenet`, and with exercise 1's best PeopleNet setup:
   `--rotations 0,90,180,270 --ignore out/01-people-detection/peoplenet/ignore/<testcase>.json`.
6. **A busier site.** Site 6 has 8 cameras: `uv run python -m lab.perceive.fetch 011_site06_standing`,
   then `plan` and `run` on it. One store day holds one scene, so give it its own `--out`.

## Folder layout

- **`tracking_zones/`:** this exercise's commands. `pipeline.py` is the run, `tracker.py`,
  `kalman.py` and `assignment.py` the tracker, `zones.py` and `metrics.py` the zones and KPIs,
  `mot.py` and `report.py` the scoring, `recording.py` the MCAP recording and its layout,
  `floorplan.py` the plan and heatmap pictures, and `mqtt.py` the publisher.
- **`zones/`:** the zone files for the store.
- **`tests/`:** tests of each part, and end-to-end tests on a made-up two-camera store, which run in
  CI without the dataset or the models.

It builds on code all the exercises share, under the repo's `lab/`, and imports nothing from
exercise 1's folder:

- **`lab/detectors`:** the models, their options and ignore zones.
- **`lab/perceive`:** the dataset reader, the camera model, the lab-tracking store, placing and
  merging, and camera corrections.
- **`lab/recording.py`:** the MCAP recorder and the layout format this exercise's recording builds on.
- **`lab/oiss`:** the OISS record writer every exercise uses.

## Not checked yet

The code was built and tested without the dataset or the models, on the made-up two-camera store and
on hand-made tracks. These need a first run on the Mac:

- **The zones.** They depend on the site, which only `plan` shows. The starter file's positions are
  placeholders.
- **A checkout line.** Perceive's sites are stores and showrooms, and whether any has a checkout or
  service counter in view isn't known yet. Draw a checkout line wherever people stand and wait. If
  none fits, the queue numbers belong on exercise 3's retail scene: the analytics take any set of
  floor tracks, so they run there once exercise 3 reads it.
- **Tracker settings on real footage.** The defaults (1 m gate, 2 s coasting, 3 sightings to confirm,
  0.5 and 0.1 score thresholds) are ByteTrack's, moved to the floor. Ceiling views and merged cameras
  may want others.
- **The Foxglove layout.** It follows exercise 1's layout file format, adds a 3D panel, and hasn't
  been opened in Foxglove yet.
- **Ground-truth timing:** the true tracks are read as starting at the first video frame.
- **Gaps.** A gap of up to 1 second (15 frames) in a track is filled with a straight line, on both the
  lab's and the true tracks. A shopper seen again after a longer gap in the same zone isn't counted as
  entering twice, but their dwell for the gap is lost.
- **MQTT** was tested against a fake broker in the tests, not against mosquitto.
- **The OISS demo:** the store day uses the demo's day-folder layout, but the demo only opens its own
  built-in day today, so a lab day can't be opened there yet.

## Data and model credits

- Perceive multiview retail tracking dataset, CC BY-NC 4.0. Its code, github.com/prcvlabs/multiview,
  is Apache 2.0, and the camera model in `lab/perceive/geometry.py` follows it.
- NVIDIA PeopleNet Transformer v2 and PeopleNet from the NGC catalog, under the NVIDIA Open Model
  License. Neither the data nor the models are committed here.
- ByteTrack: Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box",
  ECCV 2022. CLEAR MOT: Bernardin and Stiefelhagen, 2008. IDF1: Ristani et al., 2016.
