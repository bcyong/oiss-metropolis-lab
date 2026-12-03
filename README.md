# oiss-metropolis-lab

A companion to [Open Intelligent Store Specification (OISS)](https://github.com/bcyong/oiss): hands-on exercises
that turn real-world store footage and shelf photos into OISS records, using NVIDIA Metropolis models and tools.
Each exercise's output can be compared with any other source of the same records.

This repo holds the exercises and the framework they share.

## What's here

- **`vendor/oiss`:** OISS as a git submodule, pinned to the OISS 0.3 release. The schemas and the validator come
  from it, and the lab writes OISS 0.3 records.
- **`lab/oiss`:** the one way the lab writes OISS.
  - `make_record` builds the envelope: the CloudEvents fields, `source` as `urn:oiss:<store>:lab:<device>`,
    a `dataschema` at the release's published schema address, the default privacy class for the record type, and
    provenance with the record's source kind (`source_kind`, required since OISS 0.3) and marked synthetic.
  - `check` runs the OISS validator and raises `InvalidRecord` with the reasons.
  - `Day` collects one store day, checks each record against the day's store layout, and writes it in the
    OISS simulator's day-folder layout (`store-layout.json`, one `.jsonl` per record type, `manifest.json`,
    and an `index.json` listing the days).
- **`fixtures/`:** a small example store day written by `lab.oiss.example`. CI checks that it is valid OISS
  and that the writer still produces it byte for byte.
- **`lab/detectors`:** NVIDIA TAO detectors (PeopleNet, PeopleNet Transformer v2) on ONNX Runtime with
  Core ML, CUDA or the CPU: loading, decoding, a person threshold, letterboxed and turned views for ceiling cameras
  (`with_views`), ignore zones for things the detector mistakes for people (`IgnoreZones`),
  `python -m lab.detectors inspect` and `python -m lab.detectors.fetch`.
- **`lab/perceive`:** the Perceive multiview retail tracking dataset: reader, camera model, the
  lab-tracking store, zone counting into ZoneMetric, a made-up testcase for tests, and
  `python -m lab.perceive.fetch`.
- **`lab/recording.py`:** MCAP recordings of frames and detections for Foxglove.
- **`exercises/`:** one folder per exercise, each with its own code, tests and runbook. An exercise
  imports only from `lab/` and its own folder, never from another exercise.
- **`tests/`:** tests for everything in `lab/`. Each exercise's tests live in its folder, and none needs
  a dataset or model.

Lab records are always marked `synthetic: true`. The OISS identifiers spec requires that for demo and test
data, and the lab's stores and items are made up even when the footage is real.

## Setup

You need git, [uv](https://docs.astral.sh/uv/) and Python 3.11 or later. Exercises 1 to 6 run on an Apple silicon
Mac with Core ML, and on Linux with an NVIDIA GPU through CUDA. Exercise 7 runs DeepStream in its container, so it
needs Linux with an NVIDIA GPU of the Turing generation or later, such as a cloud GPU.

```sh
git clone --recurse-submodules https://github.com/bcyong/oiss-metropolis-lab
cd oiss-metropolis-lab
uv sync                 # on a Mac
uv sync --extra cuda    # on Linux with an NVIDIA GPU
uv run pytest
```

Each exercise's `--provider` option picks where its models run: `coreml` on a Mac, `cuda` on an NVIDIA GPU,
or `cpu` anywhere. A provider that isn't available is an error, not a quiet fallback to the CPU. One exception:
Core ML can't build exercise 4's Grounding DINO, so on a Mac that model runs on the CPU and says so.
Exercises 5 and 6 also call NVIDIA's hosted models, which run the same from either machine.

### On an NVIDIA GPU

On Linux x86_64 the lab installs ONNX Runtime's GPU build. `--extra cuda` adds the CUDA 12 and cuDNN libraries
as Python wheels, so the machine needs only the NVIDIA driver, not a CUDA toolkit. Exercises 1 to 6 don't use
TensorRT or DeepStream; exercise 7 runs them in DeepStream's container.

- **Which GPU:** `--provider cuda` runs on GPU 0, and `--provider cuda:1` on GPU 1, numbered as
  `nvidia-smi` numbers them. `CUDA_VISIBLE_DEVICES` works too, and takes a GPU's UUID.
- **Older GPUs:** it runs on Pascal cards such as the GTX 1060 and 1070 (compute capability 6.1). They limit
  the versions: CUDA 13 dropped Pascal, so ONNX Runtime stays at 1.26, its last PyPI release built for CUDA 12,
  and cuDNN stays below 9.11, whose later releases fail on Pascal. A 3 GB card is enough for every exercise.
- **Check it:** `uv run python -m lab.detectors inspect peoplenet-transformer` should list
  `CUDAExecutionProvider`.

If you cloned without `--recurse-submodules`, run `git submodule update --init` first.

To write the example day yourself and validate it:

```sh
uv run python -m lab.oiss.example out
uv run oiss-validate out/lab-example/2026-11-17/store-layout.json out/lab-example/2026-11-17/*.jsonl
```

## Exercises

Each exercise has its own folder under `exercises/`, with its code, tests and a README to run it.
Code more than one exercise needs goes in `lab/`. Downloads go to the repo's `data/` and `models/`, which the
exercises share, and output to `out/`, one folder per exercise such as `out/01-people-detection/`. Git ignores all three.

The NVIDIA models are TAO pretrained models from the NGC catalog, run locally, and Nemotron and NeMo
Retriever models hosted on build.nvidia.com. Exercise 4 runs the open Grounding DINO release, since NVIDIA's
hosted version is deprecated. Each exercise's README opens with its goal, the key
technologies and other libraries it uses, and the Metropolis service it stands in for.

| # | Exercise | Key technologies | OISS records |
|---|----------|------------------|--------------|
| 1 | [People detection on store cameras](exercises/01-people-detection/) | [NVIDIA PeopleNet Transformer v2](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet_transformer_v2), [NVIDIA PeopleNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet) | ZoneMetric |
| 2 | [Tracking, zones and queue analytics](exercises/02-tracking-zones/) | [NVIDIA PeopleNet Transformer v2](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet_transformer_v2), [NVIDIA PeopleNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet) | ZoneMetric |
| 3 | [Multi-camera tracking on the floor plan](exercises/03-mtmc/) | [NVIDIA ReIdentificationNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/reidentificationnet), [NVIDIA PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) footage | ShopperPath |
| 4 | [Shelf detection and planogram compliance](exercises/04-shelf/) | Grounding DINO, [NVIDIA Retail Object Recognition](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/retail_object_recognition) (optional) | ShelfObservation, Evidence |
| 5 | [Loss prevention verification](exercises/05-lp-verify/) | [NVIDIA PeopleNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet), [NVIDIA Nemotron 3 Nano Omni](https://build.nvidia.com/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning/modelcard) ([NVIDIA Cosmos Reason](https://docs.nvidia.com/cosmos/latest/reason2/) when available) | Incident, Evidence |
| 6 | [Video search and an MCP server](exercises/06-search/) | [NVIDIA PeopleNet Transformer v2](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet_transformer_v2) or [NVIDIA PeopleNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet), [NVIDIA Nemotron 3 Nano Omni](https://build.nvidia.com/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning/modelcard), [NVIDIA NeMo Retriever](https://docs.api.nvidia.com/nim/reference/nvidia-llama-3_2-nv-embedqa-1b-v2), [NVIDIA Nemotron 3 Ultra](https://build.nvidia.com/nvidia/nemotron-3-ultra-550b-a55b/modelcard), [NVIDIA PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) footage | Evidence |
| 7 | [DeepStream on a cloud GPU](exercises/07-deepstream/) | [NVIDIA DeepStream](https://docs.nvidia.com/metropolis/deepstream/dev-guide/), [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt), [NVIDIA PeopleNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet) | ZoneMetric, ShopperPath |

## Moving to a newer OISS

Pin a released tag, not a branch:

```sh
git -C vendor/oiss fetch --tags && git -C vendor/oiss checkout <tag>
```

Then set `OISS_VERSION`, `OISS_TAG` and `OISS_REF` (the tag's commit) in `lab/oiss/pin.py`, run
`uv run python -m lab.oiss.example fixtures`, and commit all of it. A test fails if the pin and the
submodule disagree, or if the version isn't one the submodule lists as released.
