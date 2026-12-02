# Exercise 3: Multi-camera tracking on the floor plan

- **Goal:** give each shopper one anonymous track across several cameras on the floor plan, scored with
  HOTA as the AI City Challenge scores it, and publish the tracks as OISS `ShopperPath` records.
- **Key technologies:** [NVIDIA ReIdentificationNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet), a TAO pretrained model from the NGC catalog, matches
  shoppers across cameras by appearance. The footage is [NVIDIA PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces), synthetic
  scenes generated with [NVIDIA Omniverse](https://docs.nvidia.com/omniverse/).
- **Metropolis counterpart:** the Multi-Camera Tracking microservice and the multi-view tracking in the
  Video Search and Summarization (VSS) blueprint.
- **Other libraries:** ONNX Runtime (Core ML or CUDA), OpenCV, NumPy for the geometry, fusion and HOTA,
  SciPy for Hungarian matching, `huggingface_hub`, the Foxglove SDK for MCAP recordings, and the OISS validator.

Follow every shopper across several store cameras, give each one a single anonymous track on the floor
plan, and publish the tracks as OISS `ShopperPath` records. This is the feed a multi-camera tracking
vendor sends today, built from NVIDIA's public SmartSpaces footage and scored the way the AI City
Challenge scores it.

```text
one SmartSpaces scene (NVIDIA PhysicalAI-SmartSpaces, 2024 subset, rendered in Omniverse)
  -> person boxes per camera (oracle boxes from the ground truth, or any detector's JSONL)
  -> per-camera tracklets: Kalman filter + Hungarian matching on box overlap
  -> each foot point cast to the floor through that camera's homography
  -> NVIDIA ReIdentificationNet embeddings of a few crops per tracklet (ONNX Runtime)
  -> tracklets clustered across cameras on floor position and appearance
  -> one fused floor track per person
  -> HOTA against the scene's ground truth, before and after the cross-camera step
  -> ShopperPath per person per 15 minutes, in an OISS store day for store lab-smartspaces
```

It stands in for NVIDIA's Multi-Camera Tracking microservice (georeferencing, clustering, global ids)
and the multi-view tracking in the VSS blueprint, which need an NVIDIA GPU and DeepStream. Everything here runs on a Mac, or on any NVIDIA GPU through CUDA.

The privacy line is drawn by the format, not by good intentions: embeddings never leave the process,
because `ShopperPath` has no field for them and the schema rejects any appearance or face field. Path ids
come from a random salt and change every 15 minutes, as the OISS spec requires.

## What you'll learn

- Georeferencing: from a pixel to a point on the floor with a ground-plane homography, and recovering a
  camera's position, yaw, pitch and field of view from its calibration (`mtmc/geometry.py`).
- What a per-camera tracker does before anything crosses cameras, and why one camera alone breaks a
  person into pieces (`mtmc/tracker.py`).
- Re-identification with a TAO model: crop, resize to 256x128, normalize, embed, compare by cosine
  similarity (`mtmc/appearance.py`).
- Cross-camera association as constrained clustering: overlap in time, distance on the floor, a walk
  speed limit across hand-offs, and appearance (`mtmc/fusion.py`).
- HOTA on floor positions, the AI City Challenge 2024 metric, written out in numpy (`mtmc/hota.py`).

## Setup

Run every command below from the repo root, after the setup in the main README. Downloads go to the
repo's `data/` and `models/` folders and output to `out/03-mtmc/`, which git ignores.

```sh
uv sync
uv run python exercises/03-mtmc/fetch/smartspaces.py --list
```

That lists the 2024 scenes that have ground truth: train (scene_001 to scene_040) and validation
(scene_041 to scene_060). The test scenes have none, so they can't be scored. The dataset card says the
set covers warehouses, hospitals, retail and more, but doesn't say which scene is which, so look before
you commit to one:

```sh
uv run python exercises/03-mtmc/fetch/smartspaces.py --list scene_041
uv run python exercises/03-mtmc/fetch/smartspaces.py scene_041 --cameras 4
uv run python -m mtmc scene scene_041 --preview out/03-mtmc/cameras/scene_041.png
```

The fetch takes `ground_truth.txt` and four cameras' `video.mp4` and `calibration.json` (about 200 MB per
camera) into `data/smartspaces/`. If the preview shows shelves and checkouts, keep it; if not, try
another scene. `--camera-ids 264 265 266` picks cameras by number, ideally ones that look at the same aisle.

The dataset is CC BY 4.0. Credit NVIDIA and the 8th AI City Challenge (Wang et al., CVPR Workshops 2024)
wherever you show its footage. The people are rendered, so no real person is shown.

`scene` also checks each camera's calibration against the ground truth. It prints which matrix it used,
which way the homography maps, and the median error of ground-truth foot points cast to the floor.
Expect a few tens of centimeters. Meters means the calibration was read wrong, and the run won't work.

Then the re-identification model:

```sh
uv run python exercises/03-mtmc/fetch/reidentificationnet.py
uv run python -m mtmc inspect
```

That downloads ReIdentificationNet (`nvidia/tao/reidentificationnet`, version `deployable_v1.2`) to
`models/reidentificationnet/`, with the NGC CLI if you have it set up and NGC's public download
otherwise. If NGC turns the script away, download that version by hand from the model's page in the NGC
catalog and unzip it there. It's under the NVIDIA Open Model License. `inspect` prints its input and
output tensors: expect one 3x256x128 input and one embedding output.

## Run it

A minute first, with color histograms instead of the model, to see that everything lines up:

```sh
uv run python -m mtmc run scene_041 --seconds 60 --appearance color
```

Then with ReIdentificationNet on Core ML, recording to MCAP for Foxglove. On an NVIDIA GPU, use
`--provider cuda`, or `cuda:1` for the second GPU `nvidia-smi` lists. The model is small: on a GTX 1060
3GB a minute of the scene takes about 40 seconds and under 400 MB of GPU memory.

```sh
uv run python -m mtmc run scene_041 --seconds 300 --provider coreml --mcap
```

And the whole scene once you're happy:

```sh
uv run python -m mtmc run scene_041 --provider coreml
```

It prints two scores. "Tracklets only" treats every camera's tracklet as its own person, which is what
you'd send with no cross-camera step: each camera counts the same shopper again, so detection accuracy
falls. "Fused" is after clustering. The gap between them is what multi-camera tracking buys.

Everything goes under `out/03-mtmc/<appearance>/`, laid out as in exercises 1 and 2, where
`<appearance>` is `reidentificationnet`, `color-histogram` or `position-only` (`--out` picks another
folder). The run ends by printing where it wrote:

```
out/03-mtmc/reidentificationnet/
  oiss/          index.json and lab-smartspaces/2026-11-17/ (store-layout.json, shopper-paths.jsonl)
  reports/       scene_041.md, scene_041.json, scene_041-floor-plan.png
  aicity/        scene_041/ (pred.txt, ground_truth.txt, scene_2_camera_id.json)
  mcap/          scene_041.mcap and scene_041.layout.json (with --mcap)
```

- `oiss/`: the OISS store day, with `store-layout.json` (the floor and every camera's position and field
  of view) and `shopper-paths.jsonl`. Check it with
  `uv run oiss-validate out/03-mtmc/reidentificationnet/oiss/lab-smartspaces/2026-11-17/store-layout.json out/03-mtmc/reidentificationnet/oiss/lab-smartspaces/2026-11-17/*.jsonl`.
- `reports/<scene>.md` and `.json`: tracklets per camera, people tracked, both scores, and the calibration
  each camera used. `<scene>-floor-plan.png` is the floor from above, cameras with their field of view,
  each fused track in its own color, and the ground truth in gray.
- `aicity/<scene>/`: the same tracks in the challenge's format, for its own evaluator.
- With `--mcap`: every camera with boxes colored by fused track, a 3D floor plan with each person as a
  dot in the same color, and people tracked against the ground truth over time. `--mcap` on its own
  records to `mcap/`, or give it a folder. In Foxglove, open the `.mcap`, then import the
  `.layout.json` beside it from the Layouts menu: cameras on the left, the floor, the counts and the
  ShopperPath records on the right.

`--gate` (meters two cameras may disagree on one person, default 1.0) and `--appearance-weight`
(default 0.5) are the two settings worth trying. `--stride 2` halves the work.

### The challenge's own evaluator

The dataset ships the AI City Challenge 2024 evaluation script. To score with it rather than the lab's
port, fetch it with `--eval` and run it on the files the lab wrote:

```sh
uv run python exercises/03-mtmc/fetch/smartspaces.py scene_041 --eval
uv run --with pandas --with scipy --with matplotlib python data/smartspaces/MTMC_Tracking_2024/eval/main.py \
  --prediction_file out/03-mtmc/reidentificationnet/aicity/scene_041/pred.txt \
  --ground_truth_file out/03-mtmc/reidentificationnet/aicity/scene_041/ground_truth.txt \
  --scene_2_camera_id_file out/03-mtmc/reidentificationnet/aicity/scene_041/scene_2_camera_id.json
```

It needs TrackEval, which the script imports. If it can't find it, the eval folder says which version to
install. The two scores should agree closely: the lab's `hota.py` is TrackEval's HOTA with the
challenge's 2 m floor-distance similarity, but it scores every 5th frame by default.

### With a real detector

The default boxes are the ground truth's, with ids removed, 5% dropped and the rest jittered, so this
exercise isolates the cross-camera problem. To use a detector instead, write its boxes as JSONL, one per
line, and pass `--detections`:

```json
{"camera": 264, "frame": 0, "box": [812, 300, 64, 170], "score": 0.91}
```

PeopleNet from exercise 1, run over the same videos, is the natural source.

## What goes to OISS

One `ShopperPath` per person per 15 minutes, at privacy class `anonymous_path`, from source
`urn:oiss:lab-smartspaces:lab:mtmc`:

- `subject` is the path id, `path-` and 8 hex characters from a salted hash, new every 15 minutes and
  every run (`--salt` fixes it for repeatable output).
- `points` are the fused floor positions once a second, in time order, in the floor-plan frame: origin at
  the southwest corner, x east, y north, in meters. The plan takes SmartSpaces' +x as east and +y as
  north and only moves the origin.
- `idValidUntil` is 15 minutes after the path id was issued, which the validator's `path-id-rotation`
  check holds every point to.
- `confidence` is how cheaply the cluster's tracklets joined, and 0.5 for a person only one camera saw.
- `provenance.model` names ReIdentificationNet and its version, and `provenance.synthetic` is true, as
  for every lab record.

The store layout has one zone, `sales-floor`, covering the floor, since SmartSpaces doesn't publish a
store map. Drawing real zones (aisles, front end) over the floor plan is a good next step, and it's what
would let exercise 2's zone metrics and these paths share one store.

## Show it

- The recording in Foxglove with its layout: one color per person, the same in every camera view and
  on the floor, beside `reports/<scene>-floor-plan.png`.
- The two HOTA lines: what a single camera gives, and what fusing cameras adds.
- The paths as moving dots in the OISS demo. Copy the contents of `out/03-mtmc/reidentificationnet/oiss/`
  into `web/public/data` of a local OISS checkout and run `npm run dev -w web`. The demo's loader hasn't
  been tried with a store other than `demo-001` yet.

## What to say about it

NVIDIA's multi-camera tracking story in one exercise: calibrated cameras put every detection on one floor
plan, a TAO re-identification model tells people apart, and clustering under physical constraints turns
many partial views into one track per person, scored with the challenge's own metric. What leaves the
store is an anonymous path whose id rotates; the embeddings that made it possible stay inside, and the
format itself won't carry them.
