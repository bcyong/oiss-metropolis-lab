# oiss-metropolis-lab

Hands-on NVIDIA Metropolis exercises for retail. Each exercise turns public store footage or shelf photos into
[Open Intelligent Store Specification (OISS)](https://github.com/bcyong/oiss) records, so its output opens in
the OISS demo and can be compared with any other source of the same records.

This repo holds the framework the exercises share. The exercises are added one at a time.

## What's here

- **`vendor/oiss`:** OISS as a git submodule, pinned to one commit. The schemas and the validator come from it.
- **`lab/oiss`:** the one way the lab writes OISS.
  - `make_record` builds the envelope: the CloudEvents fields, `source` as `urn:oiss:<store>:lab:<device>`,
    a `dataschema` pinned to the submodule's commit, the default privacy class for the record type, and
    provenance marked synthetic.
  - `check` runs the OISS validator and raises `InvalidRecord` with the reasons.
  - `Day` collects one store day, checks each record against the day's store layout, and writes it in the
    OISS simulator's day-folder layout (`store-layout.json`, one `.jsonl` per record type, `manifest.json`,
    and an `index.json` listing the days).
- **`fixtures/`:** a small example store day written by `lab.oiss.example`. CI checks that it is valid OISS
  and that the writer still produces it byte for byte.
- **`tests/`:** tests for the writer.

Lab records are always marked `synthetic: true`. The OISS identifiers spec requires that for demo and test
data, and the lab's stores and items are made up even when the footage is real.

## Setup

You need git, [uv](https://docs.astral.sh/uv/) and Python 3.11 or later. Everything runs on a Mac.

```sh
git clone --recurse-submodules https://github.com/bcyong/oiss-metropolis-lab
cd oiss-metropolis-lab
uv sync
uv run pytest
```

If you cloned without `--recurse-submodules`, run `git submodule update --init` first.

To write the example day yourself and validate it:

```sh
uv run python -m lab.oiss.example out
uv run oiss-validate out/lab-example/2026-11-17/store-layout.json out/lab-example/2026-11-17/*.jsonl
```

## Local Cosmos check

[`local-cosmos/`](local-cosmos/) runs NVIDIA Cosmos 3 Nano Reasoner on a local Linux machine with llama.cpp and
scores it on the OISS demo's ten second-look shelf frames. It needs only Python's standard library and an
OpenAI-compatible endpoint, and its README is written for an agent setting the machine up.

## Exercises

Not started. Each one will add its own package under `lab/`, a store under `stores/`, and a fetch script
for its public dataset. Downloads go to `data/` and output to `out/`, which git ignores.

| # | Exercise | OISS records | Status |
|---|----------|--------------|--------|
| 1 | People detection on store cameras | ZoneMetric | Not started |
| 2 | Tracking, zones and queue analytics | ZoneMetric | Not started |
| 3 | Multi-camera tracking on the floor plan | ShopperPath | Not started |
| 4 | Shelf detection and planogram compliance | ShelfObservation | Not started |
| 5 | Loss prevention verification | Incident, Evidence | Not started |
| 6 | Video search and an MCP server | Evidence | Not started |
| 7 | DeepStream on a cloud GPU | ZoneMetric, ShopperPath | Not started |

## Moving to a newer OISS

```sh
git -C vendor/oiss fetch && git -C vendor/oiss checkout <commit>
```

Then set `OISS_REF` in `lab/oiss/pin.py` to the same commit, run
`uv run python -m lab.oiss.example fixtures`, and commit all three. A test fails if the pin and the
submodule disagree.
