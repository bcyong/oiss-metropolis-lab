# Exercise 1: People detection on store cameras

- **Goal:** count the shoppers in each store zone from ceiling cameras, and publish the counts as OISS
  `ZoneMetric` foot-traffic records, scored against a public dataset's hand-labeled shopper positions.
- **Key technologies:** [NVIDIA PeopleNet Transformer v2](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet_transformer_v2) and [NVIDIA PeopleNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet), TAO pretrained person
  detectors from the NGC catalog.
- **Metropolis counterpart:** a DeepStream pipeline with `nvinfer` and `nvdsanalytics`, mapped step by step in
  [What DeepStream would do](#what-deepstream-would-do).
- **Other libraries:** ONNX Runtime (Core ML on a Mac, CUDA on an NVIDIA GPU), OpenCV, NumPy, `onnx` for a
  one-time model rewrite, `huggingface_hub`, the Foxglove SDK for MCAP recordings, and the OISS validator.

This exercise counts shoppers on a store floor from ceiling cameras, using NVIDIA's pretrained
PeopleNet detectors. It writes the counts out as
[OISS](https://github.com/bcyong/oiss) `ZoneMetric` records: for each zone and each one-minute
window, the average and peak number of people. A store-analytics vendor sends a
retailer this foot-traffic feed today. Here the feed is built from a public dataset of real store
video and scored against that dataset's hand-labeled shopper positions.

It runs on a Mac with Apple's Core ML, or on Linux with an NVIDIA GPU through CUDA. Either way the
models run on ONNX Runtime, so no DeepStream or TensorRT is needed. [What DeepStream would do](#what-deepstream-would-do) maps
each step to its Metropolis counterpart.

## What happens

```text
6 ceiling stereo cameras, 15 fps (Perceive multiview retail tracking, store site 3)
  1. read     left sensor of each camera, all six frames in step
  2. detect   PeopleNet Transformer v2 (or PeopleNet) on ONNX Runtime + Core ML or CUDA -> person boxes
  3. place    each box cast to the floor plan through its camera's calibration
  4. merge    the same shopper seen by several cameras becomes one person
  5. count    people in each zone, every frame
  6. publish  ZoneMetric per zone per minute, validated and written as an OISS store day
  7. score    every frame against the dataset's ground-truth shopper tracks
```

1. **Read.** Each testcase has one video per camera. Each video is a 1792x672 side-by-side stereo
   pair, and the lab uses the left sensor's 896x672 image. OpenCV reads all six cameras together,
   so frame N is the same moment in every camera.
2. **Detect.** The frame is resized to the model's 960x544 RGB input and run through one of two
   NVIDIA TAO pretrained models, both from NVIDIA's NGC catalog:
   - **PeopleNet Transformer v2 (recommended):** a DINO detection transformer with a FAN-Small
     backbone. It returns a score and a box for each of a fixed set of object queries. The lab
     keeps person boxes scoring 0.5 or more, with no NMS, because DINO learns not to repeat a box.
     TAO exports it with its attention layers as a TensorRT plugin, which ONNX Runtime can't run.
     A one-time step rewrites them into standard ONNX operators (`lab/detectors/portable.py`).
   - **PeopleNet:** a DetectNet_v2 detector on ResNet34. It returns a 34x60 grid of person, bag
     and face coverage, plus a box at each grid cell. The lab turns that grid into boxes, keeps
     persons scoring 0.4 or more, and removes duplicates with non-maximum suppression (NMS).
3. **Place.** Each box's center is taken to be at torso height, 0.9 m above the floor. The camera's
   calibration turns that pixel into a ray, and where the ray meets the 0.9 m plane is the shopper's
   spot on the floor plan, in meters. The camera model is a port of the dataset's own
   (`lab/perceive/geometry.py`).
4. **Merge.** The cameras overlap, so one shopper can appear in two or three of them. Points from
   different cameras within 0.6 m are merged into one person, strongest detection first, with at
   most one point per camera. A box touching the frame edge (within 1% of the width or height) holds
   only part of a person. It joins the nearest person within 1.5 m without moving them, and counts
   on its own only when no other camera saw anyone nearby.
5. **Count.** People are counted in each zone, every frame. By default the store has one zone,
   `sales-floor`, over the whole tracked area. A zone file in `zones/` can split it into aisles
   (see [Things to try](#things-to-try)).
6. **Publish.** Each one-minute window (`--window` changes it) becomes one `ZoneMetric` record per zone. Its `avgOccupancy`
   and `peakOccupancy` are the mean and maximum per-frame count, and its `confidence` is the mean
   detection score of the people counted. Each record is an OISS v0.3 CloudEvents envelope, checked
   against the OISS schemas as it's written. The records are saved as a store day: a
   `store-layout.json` with the floor plan, cameras and zones, then `zone-metrics.jsonl`. Records
   are marked synthetic, because the store and its IDs are made up even though the footage is real.
7. **Score.** The dataset has hand-labeled floor tracks for every shopper. A detected person counts
   as correct when it lands within 0.75 m of a tracked shopper in the same frame. That gives
   precision, recall and F1, plus the per-frame count error per zone, which is the number a store
   operator acts on.

Only the aggregates go into OISS: no box, image crop or position. The boxes, floor points and
frames go only to an optional MCAP recording on your own disk, for review in Foxglove.

## What it writes in OISS

OISS, the Open Intelligent Store Specification, is an open format for what store-intelligence
systems report, so a retailer can pool several vendors' output with its own systems, and any
analytics or agent platform can read it. This exercise plays the part of a foot-traffic vendor:
its only output is OISS, so it can sit beside any other source of the same records.

Each run writes one OISS store day for the lab's made-up store, `lab-tracking`, under
`out/01-people-detection/<model>/oiss/lab-tracking/<date>/`:

- **`store-layout.json`:** one `StoreLayout` record, the floor plan in meters, with each camera's
  position and the zones. The `ZoneMetric` records refer to these zones by ID.
- **`zone-metrics.jsonl`:** one `ZoneMetric` record per zone per one-minute window, one record per
  line.
- **`manifest.json`:** record counts and file hashes for the day. It's part of the folder layout,
  not an OISS record.

A record looks like this. It's a CloudEvents envelope with OISS's own fields
(`oissversion`, `oissstore`, `oissprivacy`), and the counts in `data`. The numbers here are
made up, and the window is two seconds long because a 30-frame run is two seconds of video:

```json
{
  "specversion": "1.0",
  "id": "zm-sales-floor-007_site03_sparse_tracks-090002",
  "source": "urn:oiss:lab-tracking:lab:people-counter",
  "type": "oiss.ZoneMetric",
  "time": "2026-11-17T09:00:02.000-08:00",
  "subject": "sales-floor",
  "dataschema": "https://raw.githubusercontent.com/bcyong/oiss/v0.3/schemas/v0.3/zone-metric.schema.json",
  "datacontenttype": "application/json",
  "oissversion": "0.3",
  "oissstore": "lab-tracking",
  "oissprivacy": "aggregate",
  "data": {
    "window": { "start": "2026-11-17T09:00:00.000-08:00", "end": "2026-11-17T09:00:02.000-08:00" },
    "location": { "zone": "sales-floor" },
    "metrics": { "avgOccupancy": 2.6, "peakOccupancy": 3 },
    "confidence": 0.817,
    "provenance": {
      "system": "oiss-metropolis-lab",
      "sourceKind": "people_counting",
      "model": { "name": "PeopleNet Transformer v2", "version": "deployable_v1.0" },
      "synthetic": true
    }
  }
}
```

- **`oissprivacy: aggregate`:** the record holds counts only, nothing about any one person.
- **`provenance`:** which system and model made it, so a consumer can weigh or compare sources.
  `sourceKind: people_counting` says what kind of source it is, so a consumer can tell it from a
  shopper tracker or a shelf camera without knowing the lab's name. `synthetic: true` is required for
  demo and test data, and the store is made up.
- **Validation:** every record is checked against the OISS v0.3 schemas as it's written, with the
  validator from the `vendor/oiss` submodule, and against the day's store layout (a `ZoneMetric`
  must name a zone the layout has). A record that fails stops the run.

## Technology used

| Part | What | Where |
|---|---|---|
| Detectors | NVIDIA PeopleNet Transformer v2 (`deployable_v1.0`) and PeopleNet (`deployable_quantized_onnx_v2.6.3`), TAO pretrained models from NGC | `lab/detectors/` |
| Inference | ONNX Runtime, with the Core ML execution provider on Apple silicon (ML Program format, all compute units), the CUDA execution provider on an NVIDIA GPU, or the CPU | `lab/detectors/models.py` |
| Model rewrite | The `onnx` package, which turns the transformer's TensorRT attention plugin into GridSample operators so any ONNX runtime can run it | `lab/detectors/portable.py` |
| Video and math | OpenCV (decoding and resizing), NumPy (camera geometry, merging, counting) | `lab/perceive/` |
| Data | Perceive multiview retail tracking dataset on Hugging Face, via `huggingface_hub` | `lab/perceive/fetch.py` |
| Output | OISS v0.3 `ZoneMetric` and `StoreLayout` records, checked by the OISS validator from the pinned `vendor/oiss` submodule | `lab/oiss/` |
| Review | MCAP recording, with a Foxglove layout built for the cameras in each run | `lab/recording.py` |
| Tooling | uv for Python and packages, pytest, GitHub Actions CI | repo root |

### What DeepStream would do

On an NVIDIA GPU in a store, Metropolis would run these steps in a DeepStream pipeline:

| Step here | In DeepStream |
|---|---|
| OpenCV reads the videos | `nvurisrcbin` and `nvstreammux` batch the camera streams |
| ONNX Runtime and Core ML run the model | `nvinfer` runs it on TensorRT. PeopleNet's download includes its `nvinfer` config and INT8 calibration file |
| Ignore zones (optional, below) | `nvdsanalytics` region-of-interest filtering |
| Counting in zones | `nvdsanalytics` region counts and overcrowding, per camera |
| Writing OISS records | `nvmsgconv` and `nvmsgbroker` send events to a message bus, and a service would turn them into OISS |

Merging cameras on a shared floor plan is what Metropolis's multi-camera tracking does, which
exercise 3 covers.

## Run it

Every command runs from the repo root, after the setup in the [main README](../../README.md)
(`git clone --recurse-submodules`, then `uv sync`). Downloads go to `data/` and `models/`, output to
`out/01-people-detection/`, and git ignores all three.

### 1. Get the video

```sh
uv run python -m lab.perceive.fetch
```

This downloads two testcases from store site 3, `006_site03_tracks` and `007_site03_sparse_tracks`,
with their camera calibration, to `data/perceive/`. No sign-in is needed. The dataset is licensed
CC BY-NC 4.0, for non-commercial research and education, and asks that no one try to identify the
people or places shown.

### 2. Get the model and make it portable

```sh
uv run python -m lab.detectors.fetch peoplenet-transformer
uv run --with onnx python -m lab.detectors portable peoplenet-transformer
uv run python -m lab.detectors inspect peoplenet-transformer
```

- `fetch` downloads PeopleNet Transformer v2 (about 200 MB) from NGC to
  `models/peoplenet-transformer/`. It uses the NGC CLI if you have it set up, and otherwise NGC's
  public download. If NGC turns it away, download `deployable_v1.0` by hand from the model's NGC page
  and unzip it there. The model is under the NVIDIA Open Model License, so read it on that page first.
- `portable` rewrites the attention layers once and saves `<name>.portable.onnx` beside the
  original, which the lab loads from then on. It runs the new model once before saving it. Add
  `--force` to redo it.
- `inspect` prints the model's input and output tensors, its labels and the execution providers
  ONNX Runtime has on your machine. On a Mac, `CoreMLExecutionProvider` should be listed, and on an
  NVIDIA GPU after `uv sync --extra cuda`, `CUDAExecutionProvider`.

### 3. Run a short check

```sh
uv run python -m people_detection run 007_site03_sparse_tracks --model peoplenet-transformer --provider coreml --limit 30 --mcap
```

This runs the first 30 frames of one testcase, six images per frame. It takes about a minute on an
Apple silicon Mac and ends with a line like:

```text
007_site03_sparse_tracks: 30 frames, 1 ZoneMetric records, 258.3 ms per image, F1 0.794, count MAE sales-floor 0.7
```

On an NVIDIA GPU, use `--provider cuda` instead, or `cuda:1` for the second GPU `nvidia-smi` lists.
On a GTX 1070 it takes about 370 ms per image.

### 4. Run both testcases in full

```sh
uv run python -m people_detection run 006_site03_tracks 007_site03_sparse_tracks --model peoplenet-transformer --provider coreml --mcap
```

Every frame of both clips runs, so this takes much longer. The two testcases are laid out on one
lab day, 2026-11-17, one after the other from 9:00 AM Pacific, since the dataset has no recording
dates. Everything the run writes goes in one folder per model, `out/01-people-detection/peoplenet-transformer/`:

```text
out/01-people-detection/peoplenet-transformer/
  oiss/                         the OISS data
    index.json                  the store days in this folder
    lab-tracking/2026-11-17/    one store day: store-layout.json, zone-metrics.jsonl, manifest.json
  mcap/                         the Foxglove recordings, one per testcase
    006_site03_tracks.mcap        with 006_site03_tracks.layout.json beside it
    007_site03_sparse_tracks.mcap with 007_site03_sparse_tracks.layout.json beside it
  reports/                      scores against the ground truth: <testcase>.md and .json
```

Each recording covers only its own clip, so neither has a gap where the lab day moves from one clip
to the next. `--mcap` with a folder after it records there instead, and `--out` moves the whole
folder.

Both clips are under a minute, so the store day holds three records: the `StoreLayout` and one
`ZoneMetric` per testcase. For more, add `--window 10` to the command: each record then covers ten
seconds, giving three for 006 and four for 007, eight records in all.

The records were validated as they were written. To check them again with the OISS validator:

```sh
uv run oiss-validate out/01-people-detection/peoplenet-transformer/oiss/lab-tracking/2026-11-17/store-layout.json out/01-people-detection/peoplenet-transformer/oiss/lab-tracking/2026-11-17/*.jsonl
```

### 5. Look at it in Foxglove

Each testcase has its own recording in `out/01-people-detection/peoplenet-transformer/mcap/`, so the short check in step 3 gives
`007_site03_sparse_tracks.mcap` there. Open one in Foxglove. Then import the layout the run wrote
beside it, such as `007_site03_sparse_tracks.layout.json`, from the Layouts menu (import from file). The run builds the layout from
the cameras in the recording:

- **Cameras:** one image panel per camera. The model's person boxes are green, and the ground
  truth's shoppers are amber circles.
- **People in each zone:** the lab's count against the ground truth's, frame by frame.
- **Person boxes per camera:** which cameras see people, and which miss them.
- **Floor:** the merged people and the ground truth's, on the floor plan.
- **ZoneMetric records:** each record at its window's time.

The topics are `/<camera>/image`, `/<camera>/people` (boxes with scores), `/<camera>/ground_truth`,
`/<camera>/ignore` (with `--ignore`), `/floor/people` (merged people, per-zone counts beside the
truth's, and per-camera box counts) and `/oiss/zone_metrics`.

The truth count is only as full as the dataset's tracks. To see which shoppers a testcase tracks, and
how many it puts on the floor at each moment:

```sh
uv run python -m people_detection truth 006_site03_tracks 007_site03_sparse_tracks
```

It lists each track's first and last frame, any frames missing in between and any points off the
floor area, then the truth count as stretches of frames. A shopper on camera with no amber circle
isn't in the tracks, and the lab's boxes on them count against its precision.

### Main options for `run`

| Option | Default | What it does |
|---|---|---|
| `--model` | `peoplenet` | `peoplenet-transformer` or `peoplenet` |
| `--provider` | `cpu` | `coreml` on a Mac; `cuda`, or `cuda:<gpu>` to pick one, on an NVIDIA GPU |
| `--limit N` | whole clip | stop after N frames per testcase |
| `--stride N` | 1 | use every Nth frame |
| `--window SECONDS` | 60 | how long each `ZoneMetric` covers; must divide an hour, such as 10, 30 or 60 |
| `--threshold` | the model's own | person score cut-off (0.5 for the transformer, 0.4 for PeopleNet) |
| `--mcap [FOLDER]` | none | also write a Foxglove recording per testcase, to `mcap/` in the output folder or the folder given |
| `--out FOLDER` | `out/01-people-detection/<model>` | where the run writes everything |
| `--ignore PATH` | none | drop boxes in learned ignore zones (see below) |
| `--offsets PATH` | none | move a camera's floor points by a learned correction (see below) |

`uv run python -m people_detection --help` lists the commands, and `<command> --help` lists every
option.

## Results so far

From runs on an Apple silicon Mac and on GTX 10-series GPUs, with the default single zone:

| Model and setup | Testcase | Frames | F1 | Count error (people) | Per image |
|---|---|---|---|---|---|
| PeopleNet, as shipped | 007 | 60 | about 0.33 | about 1.5 | |
| PeopleNet, four rotations and ignore zones | 007 | 60 | 0.595 | 0.62 | |
| PeopleNet Transformer v2, Core ML | 007 | 30 | 0.794 | 0.70 | 258 ms |
| PeopleNet Transformer v2, Core ML | 006 | 30 | 0.845 | 0.37 | 268 ms |
| PeopleNet Transformer v2, CUDA on a GTX 1070 | 007 | 30 | 0.786 | 0.67 | 376 ms |
| PeopleNet Transformer v2, CUDA on a GTX 1060 3GB | 007 | 30 | 0.786 | 0.67 | 578 ms |

Count error is the mean absolute difference between the lab's per-frame count and the ground
truth's. All settings were chosen on 007, so 006 is the fairer test.

007's ground truth tracks only two shoppers, though more are on camera. Its truth count is 2 for
the first 27.3 seconds and 1 after that, whoever else walks through. A person the lab finds who
isn't one of those two is scored as a false detection and adds to the count error, so 007's scores
read worse than the detector is. The dataset doesn't say why: its testcases named `sparse_tracks`
aren't explained, and its own results list 2 annotated tracks for 007 against 5 people its tracker
found. 006's truth count changes as shoppers come and go, from one to three. The `truth` command
lists any testcase's tracks.

- **The transformer is the better detector here.** PeopleNet learned people seen from the side,
  and these cameras look nearly straight down. Turning each frame four ways, and masking a lamp
  and a privacy blur it mistook for people, helped, but it still missed shoppers the transformer
  finds.
- **Core ML is about three times faster than the CPU** for the transformer (258 ms against 796 ms
  per image), with the same scores.
- **On a GTX 10-series GPU, PeopleNet is fast and the transformer isn't.** The network alone takes
  31 ms per image for PeopleNet on a GTX 1070 (45 ms on a 1060), but 355 ms for the transformer
  (559 ms), most of it in its backbone's convolutions. These Pascal cards have no tensor cores, so
  they run it in full 32-bit precision. CUDA's scores differ a little from Core ML's (F1 0.786
  against 0.794 on 007), since each runs the network's arithmetic in its own order.
- **Most of what's left on 007 is one camera's calibration.** `C0001025_v1` places shoppers a
  steady 0.9 m from where the ground truth has them. The `align` command below found it.
  Correcting it raises 007's F1 to 0.949, but that's the clip the correction was learned from. That
  camera places nobody on 006's floor, so the correction can't be checked there, and it stays off
  by default.

## Things to try

1. **Compare the two models and the providers.** Fetch PeopleNet with
   `uv run python -m lab.detectors.fetch peoplenet`, then time both models on each provider:

   ```sh
   uv run python -m people_detection bench 007_site03_sparse_tracks --models peoplenet,peoplenet-transformer --providers cpu,coreml
   ```

   On an NVIDIA GPU, use `--providers cpu,cuda`, or list several GPUs, such as `cuda:0,cuda:1`.

   It writes `out/01-people-detection/reports/latency.md`, with network and end-to-end milliseconds per image.
2. **Fit PeopleNet to ceiling cameras.** Three input fixes, all in `lab/detectors` so any exercise
   can use them:
   - `--threshold 0.2`: a lower person cut-off.
   - `--letterbox`: pad the 4:3 frame to 16:9 instead of stretching it.
   - `--rotations 0,90,180,270`: also detect on the frame turned three ways and merge the boxes,
     so anyone upright in some view is found. Each turn is one more network pass.

   `sweep` scores every combination against the ground truth and names the best, writing
   `out/01-people-detection/peoplenet/reports/sweep-<testcase>.md`:

   ```sh
   uv run python -m people_detection sweep 007_site03_sparse_tracks --provider coreml
   ```
3. **Ignore what isn't a person.** Installers mask fixed spots per camera that a detector mistakes
   for people. `ignore` learns them: it runs the detector over the whole clip, every 5th frame, and
   keeps each spot where a box turns up in at least a quarter of the frames and in every quarter of
   the clip. A shopper browsing a shelf stays for seconds, not the whole clip, so they aren't masked.
   Use the same detection options as the run the zones are for:

   ```sh
   uv run python -m people_detection ignore 007_site03_sparse_tracks --provider coreml --rotations 0,90,180,270
   uv run python -m people_detection run 007_site03_sparse_tracks --provider coreml --rotations 0,90,180,270 --ignore out/01-people-detection/peoplenet/ignore/007_site03_sparse_tracks.json --limit 60 --mcap
   ```

   The zones are saved in image pixels, and the recording outlines them in gray, so check in
   Foxglove that each one sits on a thing, not on a shelf where shoppers stop. The command also
   lists each camera's near misses. Add one by hand with `--zone CAMERA:x1,y1,x2,y2`. To learn again
   from the saved boxes without rerunning the detector, pass
   `--from-boxes out/01-people-detection/peoplenet/ignore/<testcase>.boxes.json`.
4. **Move the anchor.** `--anchor bottom --height 0` places each person at the box's bottom edge on
   the floor, instead of its center at torso height. Compare the scores.
5. **Draw zones.** Add `zones/site03_scene03.zones.json` in this folder to count by aisle or at the
   entrance instead of over the whole floor. [zones/README.md](zones/README.md) has the format.
   Exercise 2 builds on this.
6. **Check each camera is in step and in place.** When one camera's people land off the tracks,
   `align` scores that camera's own points against the ground truth, with its frames shifted up to a
   second each way:

   ```sh
   uv run python -m people_detection align 007_site03_sparse_tracks --model peoplenet-transformer --provider coreml
   ```

   A camera that only lines up after a shift has its timing off. A camera that no shift helps, but
   whose points sit a steady distance from the shoppers, has calibration that doesn't match the floor.
   `--camera <name>` lists that camera's points frame by frame, and `--frames 120 --stride 10` covers
   more of a long clip. `align` saves each steady error of 0.5 m or more to
   `out/01-people-detection/<model>/offsets/<testcase>.json`. Pass that file to `run` or `align` with `--offsets` to
   correct the camera. Check a correction on another testcase from the same site, because it's only
   proven where the first clip's shoppers stood.

## Folder layout

- **`people_detection/`:** this exercise's commands. `pipeline.py` is the run, `score.py` the
  scoring, and `sweep.py`, `bench.py` and `align.py` the other commands.
- **`zones/`:** optional zone files for the store.
- **`tests/`:** an end-to-end test on a made-up two-camera store, which runs in CI without the
  dataset or the models.

It builds on code all the exercises share, under the repo's `lab/`:

- **`lab/detectors`:** both models on ONNX Runtime, their decoders and download, the portable
  rewrite, the threshold, letterbox and rotation options, and ignore zones.
- **`lab/perceive`:** the dataset reader and download, the camera model, the lab-tracking store,
  placing, merging and counting, and camera corrections.
- **`lab/recording.py`:** the MCAP recording and its Foxglove layout.
- **`lab/oiss`:** the OISS record writer every exercise uses.

## Not checked yet

- **Core ML coverage:** whether Core ML runs every layer of the transformer, or hands some back to
  the CPU.
- **The transformer's preprocessing and labels:** ImageNet normalization is assumed. Its download
  has no labels file, so its classes are taken to be PeopleNet's (person, bag, face). Its scores
  against the ground truth are consistent with both.
- **The OISS demo:** the store day uses the demo's day-folder layout, but the demo only opens its
  own built-in day today, so a lab day can't be opened there yet.

## Data and model credits

- Perceive multiview retail tracking dataset, CC BY-NC 4.0. Its code, github.com/prcvlabs/multiview,
  is Apache 2.0, and the camera model in `lab/perceive/geometry.py` follows it.
- NVIDIA PeopleNet and PeopleNet Transformer v2 from the NGC catalog, under the NVIDIA Open Model
  License. Neither the data nor the models are committed here.
