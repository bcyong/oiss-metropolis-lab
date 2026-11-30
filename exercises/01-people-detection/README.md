# Exercise 1: People detection on store cameras

Count shoppers by zone from ceiling cameras with NVIDIA PeopleNet, and publish the counts as OISS
`ZoneMetric` records: average and peak occupancy per zone, per one-minute window. This is the
foot-traffic feed a store-analytics vendor sends today, built from a public dataset and checked
against its ground truth.

```text
store camera video (Perceive multiview retail tracking, 6 ceiling stereo cameras)
  -> left sensor of each camera, resized to 960x544 RGB
  -> NVIDIA PeopleNet on ONNX Runtime (CPU or Core ML on a Mac)
  -> person boxes, decoded from the DetectNet_v2 grid and de-duplicated with NMS
  -> each box cast to the floor through that camera's calibration
  -> the same shopper seen by two cameras merged into one
  -> people per zone per frame
  -> ZoneMetric per zone per minute, in an OISS store day for store lab-tracking
```

Only aggregates leave the pipeline: no box, crop or position is written to OISS. The boxes and floor
points go only to an optional MCAP recording on your own disk.

## What's in this folder

- **`people_detection/`:** the pipeline, scoring, detection-settings sweep and latency bench, run as `uv run python -m people_detection`.
- **`zones/`:** optional zone files for the store.
- **`tests/`:** an end-to-end test that runs in CI without the dataset or the model.

It builds on code the exercises share, under the repo's `lab/`:

- **`lab/detectors`:** PeopleNet and PeopleNet Transformer v2 on ONNX Runtime, their decoders and
  their download, the threshold, letterbox and rotation options, and ignore zones.
- **`lab/perceive`:** the Perceive dataset reader and camera model, the lab-tracking store, zone
  counting into ZoneMetric records, and the dataset download.
- **`lab/recording.py`:** the MCAP recording for Foxglove.
- **`lab/oiss`:** the OISS record writer every exercise uses.

## What you'll learn

- Running a TAO pretrained model outside DeepStream: its input tensor, its output tensors and how
  DetectNet_v2's coverage and box grids turn into boxes (`lab/detectors/peoplenet.py`).
- ONNX Runtime execution providers, and what Core ML on Apple silicon buys over CPU.
- Camera calibration: from a pixel to a ray to a point on the floor, and back
  (`lab/perceive/geometry.py`, a port of the dataset's own camera model).
- Multi-camera counting: overlapping views count one shopper twice unless they're merged.
- Scoring a detector the way an operator would: is the zone count right, not just are the boxes right.

## Setup on your Mac

Run every command from the repo root, after the setup in the main README. Downloads go to the
repo's `data/` and `models/`, which later exercises share, and output to `out/`.

```sh
uv sync
uv run python -m lab.perceive.fetch
uv run python -m lab.detectors.fetch peoplenet
```

The first fetch downloads two Perceive testcases from site 3 (006 and 007) with their calibration to
`data/perceive/`. No sign-in is needed. The dataset is CC BY-NC 4.0, for non-commercial research and
education, and asks that no one try to identify the people or places shown.

The second fetch downloads PeopleNet (`nvidia/tao/peoplenet`, version
`deployable_quantized_onnx_v2.6.3`) to `models/peoplenet/`: a float ONNX model of about 90 MB, its labels, its
DeepStream `nvinfer` config and an INT8 calibration file that only TensorRT uses. It uses the NGC CLI if you have it set up
(`ngc config set`), and otherwise tries NGC's public download. If NGC turns the script away, download
that version by hand from PeopleNet's page in the NGC catalog and unzip it into `models/peoplenet/`.
PeopleNet is under the NVIDIA Open Model License; read it on that page before you use the model.

Check what you got:

```sh
uv run python -m lab.detectors inspect peoplenet
```

That prints the input and output tensors (what Netron would show you), the labels and the execution
providers ONNX Runtime has on your machine. Expect one 1x3x544x960 input and two outputs, a 3-channel
coverage grid and a 12-channel box grid, both 34x60.

## Run it

A short run first, to see that everything lines up:

```sh
uv run python -m people_detection run 007_site03_sparse_tracks --limit 60 --mcap out/peoplenet.mcap
```

Then both testcases in full, on Core ML:

```sh
uv run python -m people_detection run 006_site03_tracks 007_site03_sparse_tracks --provider coreml --mcap out/peoplenet.mcap
```

The two testcases go on one lab day, 2026-11-17, one after the other from 9:00 AM Pacific (the dataset
strips recording dates). Output goes to `out/peoplenet/`:

- `lab-tracking/2026-11-17/`: the OISS store day, `store-layout.json` plus `zone-metrics.jsonl`.
- `reports/<testcase>-peoplenet.md`: the score against ground truth.

Every record is validated as it's written. You can check them again with:

```sh
uv run oiss-validate out/peoplenet/lab-tracking/2026-11-17/store-layout.json out/peoplenet/lab-tracking/2026-11-17/*.jsonl
```

## See it

Open `out/peoplenet.mcap` in Foxglove, then load the layout the run wrote beside it,
`out/peoplenet.layout.json` (Layouts menu, import from file). The run builds it from the cameras in
the recording, so it fits whichever testcase you ran:

- **Cameras:** one Image panel per camera, with PeopleNet's person boxes in green, the ground
  truth's people as amber circles and, with `--ignore`, each ignore zone outlined in gray.
- **People in each zone:** the lab's count against the ground truth's, frame by frame.
- **Person boxes per camera:** which cameras see people and which miss them.
- **Floor:** the current `/floor/people` message, with the merged people and the ground truth's.
- **ZoneMetric records:** each record at its window's time.

The topics behind it:

- `/<camera>/image`: the left sensor frame.
- `/<camera>/people`: PeopleNet's person boxes, labeled Human with the score.
- `/<camera>/ground_truth`: where the dataset's tracks put each shopper, projected into the image.
- `/<camera>/ignore`: with `--ignore`, the camera's ignore zones and how many boxes each frame they dropped.
- `/floor/people`: per frame, the merged people, per-zone counts (`counts`, with `truth` beside
  them), per-camera boxes, boxes ignore zones dropped and boxes that reached the floor (`cameras`), and the ground truth's floor
  points (`truth`).
- `/oiss/zone_metrics`: each ZoneMetric record.

## Read the score

Each report has two parts:

- **Detection:** precision, recall and F1, where a merged floor point matches a ground-truth track
  point within 0.75 m, and the mean floor-position error of the matches.
- **Counts:** per zone, the mean absolute error and bias of the per-frame count, and each window's
  `avgOccupancy` and `peakOccupancy` beside what the ground truth gives.

The count numbers are the ones a store operator cares about: a staffing or queue decision runs on them.

## Things to try

1. **Bench the execution providers.** `uv run python -m people_detection bench 007_site03_sparse_tracks --models peoplenet --providers cpu,coreml`
   writes `out/reports/latency.md` with network and end-to-end milliseconds per image.
2. **Fit PeopleNet to ceiling cameras.** PeopleNet learned people seen from the side, upright in the
   frame. These cameras look nearly straight down, so shoppers lie along lines out from the image
   center, and stretching the 4:3 sensor to PeopleNet's 16:9 input squashes them too. Three fixes on
   the input, all in `lab/detectors` for any exercise to use:
   - `--threshold 0.2`: a lower person cut-off than PeopleNet's 0.4.
   - `--letterbox`: pad the frame to 16:9 instead of stretching it.
   - `--rotations 0,90,180,270`: also detect on the frame turned three ways and merge the boxes, so
     anyone upright in some view is found. Each turn is one more network pass.

   The sweep scores every combination against the ground truth and names the best:

   ```sh
   uv run python -m people_detection sweep 007_site03_sparse_tracks --provider coreml
   ```

   It writes `out/peoplenet/reports/sweep-007_site03_sparse_tracks.md`. Each view setup runs the
   network once, and the other thresholds replay its boxes.
3. **Ignore what isn't a person.** In `007_site03_sparse_tracks`, PeopleNet calls part of a hanging
   lamp a person in `C0001025_v1`, and a privacy blur in `C0001053_v5`. Installers mask spots like
   these per camera (DeepStream's analytics plugin calls them ROI filters). The `ignore` command
   learns them: it runs the detector over the whole clip, every 5th frame, and keeps each spot where a
   box turns up in at least a quarter of the frames and at least once in every quarter of the clip. A
   shopper browsing a shelf stands still for seconds, not from the first minute to the last, so they
   stay in. On this clip the lamp had boxes in 31% of frames; the busiest spot a still shopper made
   was 14%.
   Use the same detection flags as the run:

   ```sh
   uv run python -m people_detection ignore 007_site03_sparse_tracks --provider coreml --rotations 0,90,180,270
   uv run python -m people_detection run 007_site03_sparse_tracks --provider coreml --rotations 0,90,180,270 --ignore out/peoplenet/ignore/007_site03_sparse_tracks.json --limit 60 --mcap out/peoplenet.mcap
   ```

   The zones are in `out/peoplenet/ignore/007_site03_sparse_tracks.json`, in image pixels, and the
   recording outlines them in gray, so check in Foxglove that each one sits on a thing, not a shelf
   where shoppers stop. A box that overlaps a zone by IoU 0.5 or more is dropped; someone walking past
   overlaps it only partly. `sweep` takes `--ignore` too.

   The blur scores near the threshold and turns up in only 11% of frames, which a shopper who stops a
   while can match, so learning can't tell it from one. Draw that zone by hand with `--zone`, in image
   pixels, from the near miss the command lists for that camera:

   ```sh
   uv run python -m people_detection ignore 007_site03_sparse_tracks --from-boxes out/peoplenet/ignore/007_site03_sparse_tracks.boxes.json --zone C0001053_v5:714,63,894,356
   ```

   The command also lists each camera's busiest spots that fell short, with their share of frames
   in each quarter of the clip, and saves every box it saw beside the zones as `.boxes.json`. Learn
   again from those with other settings, without running the detector:

   ```sh
   uv run python -m people_detection ignore 007_site03_sparse_tracks --from-boxes out/peoplenet/ignore/007_site03_sparse_tracks.boxes.json --min-share 0.15 --group-iou 0.5
   ```
4. **Move the anchor.** These cameras look nearly straight down, so the box center at torso height
   (`--anchor center --height 0.9`, the default) should place people better than the box bottom on the
   floor (`--anchor bottom --height 0`). Run both and compare the position error.
5. **Draw zones.** The store has one zone, `sales-floor`, over the tracked area. Add
   `zones/site03_scene03.zones.json` in this folder to count by aisle or by the entrance instead;
   [zones/README.md](zones/README.md) has the format. Exercise 2 builds on this.
6. **Try PeopleNet Transformer v2.** Fetch it with `uv run python -m lab.detectors.fetch peoplenet-transformer`
   (about 200 MB). TAO exports it for DeepStream, so its deformable attention layers are a TensorRT
   plugin that ONNX Runtime can't run; rewrite them once into standard ONNX ops:

   ```sh
   uv run --with onnx python -m lab.detectors portable peoplenet-transformer
   ```

   That saves `<name>.portable.onnx` beside the original, which the lab then loads (add `--force` to
   redo it after the rewrite changes). Check its labels
   with `inspect`, then run with `--model peoplenet-transformer` and bench both models. It's a DINO
   detector with a FAN-Small backbone: much slower without TensorRT, and expected to do better on
   crowded and partly hidden shoppers.
7. **Check each camera is in step and in place.** When one camera's people land off the tracks,
   `align` scores that camera's own points with its frames shifted up to a second each way:

   ```sh
   uv run python -m people_detection align 007_site03_sparse_tracks --model peoplenet-transformer --provider coreml
   ```

   A camera that lines up only after a shift is out of step; one that no shift helps, with a steady
   step toward the truth, has calibration that doesn't match the floor. `--camera <name>` lists that
   camera's steps frame by frame. `align` saves each steady step of 0.5 m or more to
   `out/<model>/offsets/<testcase>.json`; pass that file to `run` or `align` with `--offsets` to
   correct the camera, and check the correction on another testcase of the same site, since it only
   holds where the first clip's shoppers stood.

   On `007_site03_sparse_tracks`, every camera is in step. `C0001025_v1` is the one out of place: its
   points land a steady +0.91, +0.29 m from the shoppers (spread 0.11 m), so its recorded position
   doesn't match the floor. Correcting it raised 007's F1 from 0.794 to 0.949 and cut the count MAE
   from 0.7 to 0.067, but that is the clip the correction was learned on, and all its points sat in
   one patch about 0.3 by 0.4 m. On `006_site03_tracks`, the only other site03 testcase,
   `C0001025_v1` placed nobody on the floor in 120 frames taken every 10th, with or without the
   correction, so the correction can't be checked there. It stays off unless you pass `--offsets`.

## What's not checked yet

The code was built and tested without the dataset or the model, on a made-up two-camera store in
`lab/perceive/synthetic.py`. These need your first run to confirm:

- **Recall:** the first 60-frame run of `007_site03_sparse_tracks` on a Mac matched 86% of its points to
  a shopper, within 0.17 m on average, so the camera geometry, the ground-truth timing and the sensor
  half line up, and PeopleNet's tensors match its config. But it found only 1 shopper in 5 (recall 0.2).
  The best detection settings, four turns at 0.4, brought F1 to 0.5. Four cameras then placed every
  box on a shopper; the misses were a lamp and a privacy blur, and `C0001020_v1`, `C0001025_v1` and
  `C0001053_v5` not finding the shopper each has in view. Ignore zones for the lamp and the blur
  raised F1 to 0.595, but the count MAE rose from 0.333 to 0.617: the false boxes had been making up
  for missed shoppers in the count. Those three cameras' misses are what's left.
- **The transformer's input:** ImageNet normalization is assumed. Its download has no labels file, and
  it returns four classes: TAO numbers classes from 1, so class 0 is taken as unused and the rest as
  PeopleNet's person, bag and face. The portable rewrite of its attention layers matches a
  step-by-step reference on small made-up inputs. On 30 frames of `007_site03_sparse_tracks` on a
  Mac's CPU it scored F1 0.783 (PeopleNet's best was 0.5), at 1.65 s per image with the first
  rewrite. The rewrite now uses one GridSample per level and fixes the batch size at 1, which
  brought the network to 796 ms per image on CPU and 258 ms on Core ML (10-frame bench). Core ML
  scores the same as the CPU on those 30 frames: F1 0.783, count MAE 0.767. Merging boxes cut off
  by the frame edge (within 1% of the width or height) into the nearest whole person raised that to
  F1 0.794, count MAE 0.7. On `006_site03_tracks`, which nothing here was tuned on, it scored F1
  0.845, count MAE 0.367, and its cameras all landed within 0.75 m of a shopper 92 to 100% of the
  time with no frame shift.
- **Core ML:** whether Core ML takes every layer of the model, or hands some back to the CPU. The
  bench shows which provider actually ran.
- **The OISS demo:** the store day uses the demo's day-folder layout, but the demo only opens its own
  built-in day today, so a lab day can't be opened in it yet.

## Data and model credits

- Perceive multiview retail tracking dataset, CC BY-NC 4.0. Its code, github.com/prcvlabs/multiview, is
  Apache 2.0; the camera model in `lab/perceive/geometry.py` follows it.
- NVIDIA PeopleNet and PeopleNet Transformer v2 from the NGC catalog, NVIDIA Open Model License.
  Neither the data nor the models are committed here.
