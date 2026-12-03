# Exercise 7: DeepStream on a cloud GPU

- **Goal:** run exercise 1's people detector in a DeepStream pipeline on an NVIDIA GPU, measure how many
  store camera streams one GPU keeps up with, check its output against exercise 1's, and map DeepStream's
  messages to OISS `ZoneMetric` and `ShopperPath` records with an adapter.
- **Key technologies:** [NVIDIA DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/) 9.2 in
  its container, [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) through DeepStream's `nvinfer`, and
  [NVIDIA PeopleNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet), the TAO pretrained
  person detector exercise 1 runs.
- **Metropolis counterpart:** this exercise runs DeepStream itself: `nvinfer`, `nvtracker` and `nvmsgconv`,
  the parts exercises 1 and 2 write out in Python.
- **Other libraries:** GStreamer's `gst-launch-1.0`, Docker with the NVIDIA Container Toolkit, ONNX Runtime
  for the comparison, NumPy, the Foxglove SDK for MCAP recordings, and the OISS validator.

The other exercises run on a Mac. This one needs a Linux machine with an NVIDIA GPU, such as a cloud GPU
rented by the hour. The data, the model and the OISS output are the same as exercise 1's.

## What happens

```text
On the GPU machine, in DeepStream's container (gpu.sh, which runs gpu.py):
  1. decode   nvurisrcbin decodes each camera's MP4 on the GPU
  2. crop     nvvideoconvert keeps the left sensor of the 1792x672 stereo frame (896x672)
  3. batch    nvstreammux batches one frame from each stream
  4. detect   nvinfer runs PeopleNet on TensorRT, INT8 with the model's calibration file
  5. track    nvtracker (NvDCF) gives each person an ID within each camera
  6. message  nvmsgconv writes one JSON message per frame, DeepStream's minimal schema
  7. measure  the same pipeline on 6, 12, 24... looping streams, to find how many keep up

On the host, with uv:
  8. compare  exercise 1's ONNX Runtime PeopleNet on the same frames (reference)
  9. adapt    the messages become OISS records (adapt): boxes -> floor points -> ZoneMetric,
              per-camera tracks joined across cameras -> ShopperPath
 10. report   reports/summary.md: the GPU, the streams it kept up with, frames per second,
              and how closely the boxes match exercise 1's
```

1. **Decode, crop, batch.** Each Perceive video holds both sensors of a stereo camera side by side.
   `nvvideoconvert`'s `src-crop` keeps the left one, as exercise 1 does, and `nvstreammux` batches the
   frames at 896x672, so DeepStream's boxes come out in the same pixels as exercise 1's.
2. **Detect.** `nvinfer` builds a TensorRT engine from PeopleNet's ONNX file on the first run and saves it
   beside the model, so later runs load it in seconds. The config (`prepare`) takes the model's tensor names,
   scaling and INT8 calibration file from the `nvinfer` config in PeopleNet's NGC download, and sets the rest
   to match exercise 1: a person score of 0.4, non-maximum suppression at an overlap of 0.5, frames stretched
   to 960x544.
3. **Track.** `nvtracker` with DeepStream's NvDCF config follows each person within one camera.
4. **Message.** `nvmsgconv` with `msg2p-newapi=1` builds a message from each frame's detections, in
   DeepStream's minimal schema, and `debug-payload-dir` saves the messages to disk. A deployment would send
   them to a message broker through `nvmsgbroker` instead.
5. **Run twice per camera.** `gpu.py run` runs each camera once without the tracker (`detect`) and once with
   it (`track`). The detect pass gives the boxes `nvinfer` found, for the counts and the comparison; the
   tracker moves boxes, so its pass is used only for paths.
6. **Measure.** `gpu.py bench` runs 6, then 12, 24, 48 and 96 streams at once, made of the testcase's six
   cameras repeated and looping, with the detector and tracker on every frame. For each count it reads the
   frame rate `fpsdisplaysink` reports over 20 seconds. A camera sends 15 frames a second, so the GPU keeps up
   while each stream gets 15 or more; it stops at the first count that falls behind.
7. **Compare.** `reference` runs PeopleNet in ONNX Runtime with exercise 1's decoder on every fifth frame.
   `adapt` pairs the two sets of boxes per frame at an intersection over union of 0.5, and counts the people
   each puts on the floor.
8. **Adapt.** The adapter reads the messages and builds OISS records:
   - **ZoneMetric:** the detect pass's boxes go through exercise 1's shared code (`lab/perceive/occupancy.py`):
     each box is cast to the floor plan through its camera's calibration, points from overlapping cameras
     within 0.6 m merge into one person, and people are counted per zone per minute.
   - **ShopperPath:** `nvtracker`'s IDs hold within one camera, so a shopper under three cameras has three.
     The adapter casts each tracked box to the floor and joins two cameras' tracks into one shopper when their
     points stay within 0.6 m of each other for 8 frames (or half the shorter track). It never joins two
     tracks from one camera that are on screen at the same time. Each shopper's path keeps one point a second
     under a random path ID.
   - A message or box the adapter can't read is left out and counted in the report with the reason.

## What it writes in OISS

The same store day as exercises 1 and 2, for the lab's made-up store `lab-tracking`, under
`out/07-deepstream/peoplenet/oiss/lab-tracking/<date>/`:

- **`store-layout.json`:** the floor plan and cameras, as in exercise 1.
- **`zone-metrics.jsonl`:** one `ZoneMetric` per zone per window with `avgOccupancy` and `peakOccupancy`.
  DeepStream's minimal messages carry no detector score, so these records have no `confidence`.
- **`shopper-paths.jsonl`:** one `ShopperPath` per shopper, one point a second, `objectClass` `Human`.
- **`manifest.json`:** record counts and file hashes for the day.

Provenance names DeepStream as the system that produced the records and the adapter that mapped them:

```json
"provenance": {
  "system": "NVIDIA DeepStream 9.2.0",
  "adapter": { "name": "oiss-metropolis-lab deepstream adapter", "version": "0.1" },
  "sourceKind": "people_counting",
  "model": { "name": "PeopleNet", "version": "deployable_quantized_onnx_v2.6.3" },
  "synthetic": true
}
```

`ShopperPath` records have `sourceKind` `shopper_tracking`. Neither carries a box, an image or a track ID
from DeepStream.

## Technology used

| Part | What | Where |
|---|---|---|
| Video pipeline | NVIDIA DeepStream 9.2 in its container: `nvurisrcbin`, `nvvideoconvert`, `nvstreammux`, run with `gst-launch-1.0` | `deepstream_oiss/gpu.py`, `gpu.sh` |
| Detector | NVIDIA PeopleNet on NVIDIA TensorRT through `nvinfer`, INT8 | `deepstream_oiss/configs.py` |
| Tracker | `nvtracker` with NvDCF, per camera | `deepstream_oiss/gpu.py` |
| Messages | `nvmsgconv`, DeepStream's minimal schema, one message per frame | `deepstream_oiss/payloads.py` |
| Throughput | `fpsdisplaysink` on 6 to 96 looping streams | `deepstream_oiss/gpu.py` |
| Reference | Exercise 1's PeopleNet on ONNX Runtime, shared in `lab/detectors` | `deepstream_oiss/__main__.py`, `match.py` |
| Adapter | Messages to OISS: floor casting and merging shared with exercise 1, a cross-camera join of tracks | `deepstream_oiss/adapter.py`, `paths.py`, `lab/perceive/` |
| Output | OISS v0.3 `ZoneMetric`, `ShopperPath` and `StoreLayout` records, checked by the OISS validator | `lab/oiss/` |
| Review | MCAP recordings of the frames with DeepStream's boxes, for Foxglove | `lab/recording.py` |
| Tooling | uv, pytest, Docker, GitHub Actions CI | repo root |

## What you need

- **A Linux machine with an NVIDIA GPU** of the Turing generation or later: T4, A10, L4, L40S, A100, H100, or a
  GeForce RTX card. DeepStream 9.2 doesn't support Pascal cards such as the GTX 1070. A cloud GPU rented by the
  hour works. An L4 is a common choice for video analytics; the pipeline only decodes, so a GPU without video
  encoders, such as an A100 or H100, works too.
- **NVIDIA driver 595.58.03 or later**, which DeepStream 9.2 needs. Many cloud images ship an older driver, so
  check `nvidia-smi` first.
- **Docker and the NVIDIA Container Toolkit**, so containers can use the GPU. Most GPU cloud images include both.
- **Free disk space** for DeepStream's container (several gigabytes), the dataset and the engines.
- **uv and git**, as for the other exercises.

## Run it

All of this runs on the GPU machine. Steps 6 and 7 can run on a Mac instead, after copying
`out/07-deepstream/` there.

### 1. Check the machine

```sh
nvidia-smi
docker run --rm --gpus all ubuntu nvidia-smi
```

The first shows the GPU and driver version; the second shows that containers can use the GPU.

### 2. Set up the lab

```sh
git clone --recurse-submodules https://github.com/bcyong/oiss-metropolis-lab
cd oiss-metropolis-lab
uv sync --extra cuda
```

### 3. Get the video and the model

```sh
uv run python -m lab.perceive.fetch
uv run python -m lab.detectors.fetch peoplenet
```

The first downloads Perceive testcases 006 and 007 with their camera calibration to `data/perceive/`, as for
exercise 1. The second downloads PeopleNet's ONNX file, labels, INT8 calibration file and `nvinfer` config
from NGC to `models/peoplenet/`.

### 4. Write the DeepStream configs

```sh
uv run python -m deepstream_oiss prepare 006_site03_tracks 007_site03_sparse_tracks
```

This writes `out/07-deepstream/peoplenet/deepstream/configs/` (the `nvinfer`, labels and `nvmsgconv`
configs) and `plan.json`, the list of camera videos `gpu.py` runs.

### 5. Run DeepStream

```sh
docker run --rm --gpus all -e HOST_UID=$(id -u) -e HOST_GID=$(id -g) \
  -v "$PWD":/lab -w /lab ghcr.io/nvidia/deepstream:9.2-samples-multiarch \
  bash exercises/07-deepstream/gpu.sh all
```

The first time, Docker downloads DeepStream's samples container from NVIDIA's registry, which takes a while.

`gpu.sh all` does three things in order:

1. **`check`:** prints the GPU, driver and DeepStream version, and checks the GStreamer elements and videos
   are there.
2. **`run`:** the detect and track passes for each camera of each testcase, 24 pipeline runs for the two
   testcases. The first builds PeopleNet's TensorRT engine, which takes a few minutes.
3. **`bench`:** the throughput runs. Each stream count builds its own engine the first time, so allow several
   minutes for this step.

Two optional installs happen inside the container only, and are gone when it exits:

- **GStreamer plugins:** if the container can't read MP4 files (no `qtdemux` element), `gpu.sh` runs
  DeepStream's own `user_additional_install.sh`, which installs the GStreamer plugin packages DeepStream's
  containers leave out.
- **Python:** if the image has no `python3`, `gpu.sh` installs it, since `gpu.py` is a Python script.

`HOST_UID` and `HOST_GID` let `gpu.sh` give the files it writes back to your user, since the container runs as
root.

To run one step: `bash exercises/07-deepstream/gpu.sh run` (or `check`, `bench`).
`python3 exercises/07-deepstream/deepstream_oiss/gpu.py --help` lists the options.

### 6. Run the reference

```sh
uv run python -m deepstream_oiss reference 006_site03_tracks 007_site03_sparse_tracks --provider cuda
```

This runs exercise 1's PeopleNet in ONNX Runtime on every fifth frame and saves the boxes to
`out/07-deepstream/peoplenet/reference/`. On a Mac, use `--provider coreml`.

### 7. Map the messages to OISS and write the summary

```sh
uv run python -m deepstream_oiss adapt 006_site03_tracks 007_site03_sparse_tracks --mcap
```

This writes the OISS store day, `reports/summary.md`, and with `--mcap` one Foxglove recording per testcase
with DeepStream's boxes on the frames. To check the records:

```sh
uv run oiss-validate out/07-deepstream/peoplenet/oiss/lab-tracking/2026-11-17/store-layout.json out/07-deepstream/peoplenet/oiss/lab-tracking/2026-11-17/*.jsonl
```

### Read the summary

`out/07-deepstream/peoplenet/reports/summary.md` opens with four figures:

- **GPU:** the GPU, its driver and the DeepStream version, from `gpu.json`.
- **Streams in real time:** the most streams that each got 15 frames a second or more, from `bench.json`.
- **Frames per second:** all streams together at that count, and per stream.
- **Match with exercise 1:** the share of person boxes DeepStream and ONNX Runtime agree on (F1 at an
  intersection over union of 0.5), with the box counts.

A table by testcase follows, with the records written, the camera tracks and the floor-count difference.
`reports/summary.json` holds the same figures, and `reports/<testcase>.json` the details, including any
messages left out and why.

### Main options

`prepare`:

| Option | Default | What it does |
|---|---|---|
| `--precision` | `auto` | TensorRT precision: `int8` with the model's calibration file, or `fp16` or `fp32`. `auto` is INT8 when the calibration file is there |
| `--threshold` | `0.4` | person score cut-off |

`gpu.py` (after `gpu.sh`):

| Option | Default | What it does |
|---|---|---|
| `--passes` | `detect,track` | which `run` passes |
| `--streams` | `6,12,24,48,96` | stream counts `bench` tries, stopping once one falls behind |
| `--seconds` | `20` | seconds `bench` measures each count |
| `--tracker` | NvDCF | another tracker config file from the container, such as IOU |

`adapt`:

| Option | Default | What it does |
|---|---|---|
| `--window` | `60` | seconds per `ZoneMetric` window; must divide an hour |
| `--zones` | one `sales-floor` zone | a folder of `<scene>.zones.json` files, such as `exercises/01-people-detection/zones` |
| `--mcap` | off | record frames, DeepStream's boxes and the records for Foxglove |
| `--start` | `2026-11-17T09:00:00-08:00` | lab-day time of the first testcase's first frame |

`reference`: `--provider` (`cpu`, `coreml`, `cuda`), `--stride` (default 5) and `--limit`.

## Things to try

- **FP16 against INT8:** `prepare --precision fp16`, delete `out/07-deepstream/peoplenet/deepstream/payloads/`,
  run DeepStream and `adapt` again, and compare the match and the streams.
- **The IOU tracker:** `gpu.sh run --tracker /opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_tracker_IOU.yml`
  and compare the camera tracks and paths.
- **Zones:** `adapt --zones exercises/01-people-detection/zones` with a zone file for the site.
- **A bigger GPU:** run `bench` on another GPU type and compare `bench.json`.

## Folder layout

```text
exercises/07-deepstream/
  README.md
  gpu.sh                 runs gpu.py in DeepStream's container
  deepstream_oiss/
    __main__.py          prepare, reference and adapt
    gpu.py               the DeepStream pipelines (standard library only, runs in the container)
    configs.py           nvinfer, labels and nvmsgconv configs, and plan.json
    payloads.py          reads nvmsgconv's messages
    adapter.py           messages to OISS ZoneMetric
    paths.py             per-camera tracks joined into OISS ShopperPath
    match.py             DeepStream's boxes against exercise 1's
    report.py            reports/summary.md
  tests/

out/07-deepstream/peoplenet/
  deepstream/            configs/, plan.json, payloads/, runs.json, bench.json, gpu.json
  reference/             exercise 1's boxes on the same frames
  oiss/                  the OISS store day
  mcap/                  Foxglove recordings, with --mcap
  reports/               summary.md, summary.json, one report per testcase
```

## Not checked yet

The tests make up DeepStream's messages from the lab's two-camera test scene; nothing here has run on a GPU
yet. These are written from DeepStream's documentation and samples and haven't been seen working:

- **The message format.** The minimal schema's object string (`id|left|top|right|bottom|label`) and the frame
  number in `id` come from DeepStream's source and forum posts. The adapter also reads a score after the label,
  more fields and boxes in stereo-frame pixels, and the report lists anything it couldn't read. If the
  messages differ, fix `payloads.py` and run `adapt` again; DeepStream needn't run again.
- **`debug-payload-dir`.** The documentation doesn't say how it names or splits files, so every file in the
  folder is read.
- **The pipeline string.** The crop on `nvvideoconvert`, `nvurisrcbin`'s pads under `gst-launch-1.0`, and
  `file-loop` for the throughput runs. If `run` fails, `payloads/<pass>/<testcase>/<camera>/gst-launch.log`
  has GStreamer's output.
- **The tracker config's name and path** in DeepStream 9.2's container. `gpu.py check` prints the one it found.
- **The engine file name.** `prepare` names the engine as `nvinfer` names one it builds, so later runs load it.
  If `nvinfer` rebuilds the engine on every run, set `model-engine-file` in `configs/nvinfer.txt`.
- **Older drivers.** Data-center GPUs may run DeepStream 9.2 on an older data-center driver through CUDA forward
  compatibility. DeepStream 8.0's container may run on a 570 driver with the same pipeline. Neither has been
  tried. `gpu.sh all` stops when the driver is older than 595.58.03; `gpu.sh run` and `gpu.sh bench` skip that
  check.
- **The cross-camera join** on real footage. It joins tracks by floor distance alone, so two shoppers walking
  together may join.
- **The OISS demo:** as for the other exercises, the demo opens only its own built-in day today.

## Data and model credits

- Perceive multiview retail tracking dataset, CC BY-NC 4.0, as in exercise 1.
- NVIDIA PeopleNet from the NGC catalog, under the NVIDIA Open Model License.
- NVIDIA DeepStream SDK and its container, under NVIDIA's DeepStream license, pulled from NVIDIA's registry and
  not included here.
