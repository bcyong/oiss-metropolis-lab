# Exercise 4: Shelf detection and planogram compliance

- **Goal:** check shelf photos against a planogram the way fixed shelf cameras do, and publish on-shelf
  availability, fill level and misplaced items as OISS `ShelfObservation` records, with `Evidence` behind
  every exception.
- **Key technologies:** [NVIDIA Retail Object Recognition](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/retail_object_recognition), a TAO pretrained model from the NGC catalog,
  matches each product to its planogram item when run with `--embedder retail-recognition`. The default
  is a color signature that needs no model. NVIDIA's hosted [NV-Grounding-DINO](https://build.nvidia.com/nvidia/nv-grounding-dino/modelcard), its commercially
  licensed Grounding DINO, is deprecated, so detection runs the open Grounding DINO release.
- **Metropolis counterpart:** the Few-Shot Product Recognition workflow: detect, embed, match to reference
  images.
- **Other libraries:** Grounding DINO (IDEA Research) through Hugging Face Transformers and PyTorch, in the
  `grounding-dino` extra; ONNX Runtime (Core ML or CUDA) for Retail Object Recognition; OpenCV, NumPy,
  the Foxglove SDK for MCAP recordings, and the OISS validator.

Check published shelf photos against a planogram, the way a store's fixed shelf cameras do,
and publish what they find as OISS `ShelfObservation` records: on-shelf availability (in
stock, low stock, out of stock), the fill level of each facing, and misplaced items, with an
`Evidence` record behind every exception. The detection runs on your Mac with Grounding DINO,
the open model behind NVIDIA's NV Grounding DINO.

```text
shelf photo (Supermarket Shelves, one gondola section per photo)
  -> planogram from the dataset's own boxes: shelves from price-tag rows, a facing per tag,
     capacity, a GS1 02 item number and a reference crop per facing
  -> two looks five minutes apart (the photo, then the same photo a little brighter)
  -> products and empty shelf space: Grounding DINO (open vocabulary), run locally through
     Hugging Face Transformers and PyTorch
  -> each facing: units over capacity = fillLevel, rounded to 5% -> status
  -> each unit's crop matched to the facings' reference crops: observedGtin vs planogramGtin
     (NVIDIA Retail Object Recognition embeddings, as in Few-Shot Product Recognition)
  -> reads that hold for both looks -> ShelfObservation, plus Evidence (crop of the facing)
     for every low, empty or misplaced read, in an OISS store day for store lab-shelves
```

In Metropolis terms this is the Few-Shot Product Recognition workflow: detect, embed, match to
reference images. It stands in for the OISS demo's in-house shelf cameras, which the demo
already describes as running on Metropolis.

## What you'll learn

- What open-vocabulary detection buys you: Grounding DINO is asked for `product . empty shelf`
  and finds the gaps themselves, where a fixed-class retail detector only knows "retail item"
  and leaves the gaps to be worked out from the boxes it found (`shelf/gaps.py` does that).
- How Grounding DINO answers: a score for every pair of box and prompt word, which
  `shelf/detectors.py` turns into one class per box.
- How a planogram is laid out: fixture, shelf (level 0 at the bottom), facing (left to
  right), item, facings and capacity (`shelf/planogram.py`).
- How a shelf read becomes a record any planogram system can check: `status`, `fillLevel`,
  `planogramGtin` and `observedGtin` on one facing, with the evidence's retention and access.
- Why a fixed camera holds a change until it repeats (`agree` in `shelf/compliance.py`).

## The data

- **Supermarket Shelves** (Humans in the Loop): 45 shelf photos with 11,743 boxes in two
  classes, Product and Price. CC0 1.0, open for commercial use. Becomes store `lab-shelves`.
- **SKU-110K** (Goldman et al., CVPR 2019): about 11,700 dense shelf photos with product
  boxes only. Academic and non-commercial use only, so keep its photos off any public page.
  Its test split (2,936 photos) is for gap detection at scale.

The photos don't say which products they show, so every item gets a made-up GS1 02 number
and every record is marked `synthetic: true`, as the OISS identifiers spec asks for test data.

## Setup on your Mac

From the repo root, after the setup in the main README:

```sh
uv sync
```

**Supermarket Shelves** comes through a short form on the publisher's page, which is yours to
fill in. Open
[the dataset's page](https://humansintheloop.org/resources/datasets/supermarket-shelves-dataset/),
submit the form and download the dataset. Then point the script at what you downloaded,
the .zip or the folder that holds both `images/` and `annotations/` (given `images/` alone,
it takes the folder above):

```sh
uv run python exercises/04-shelf/fetch/supermarket_shelves.py --from ~/Downloads/<the .zip or folder>
uv run python -m shelf info
```

`info` lists each photo with the shelves and facings its price tags give, and marks with `*`
the ones whose planogram is usable: at least 8 facings, and at most a quarter of them with no
product. A few photos have no price tags at all, and on some tilted ones the tags split into
too many shelves, so most facings come out empty. `run` takes the first five marked photos
unless you name photos yourself. The reader takes Supervisely, COCO or Pascal VOC labels.

That's all step 1 needs. The rest is optional, and each piece adds one thing:

| Download | What it adds | Used in | Size | Skip it and |
|---|---|---|---|---|
| Grounding DINO | A real detector: finds products and empty shelf in the pixels, instead of reading the dataset's boxes | Steps 2 to 5 | About 1.3 GB (PyTorch and the model) | Only step 1 runs: the planogram logic on the dataset's own boxes |
| Retail Object Recognition | NVIDIA's product-matching model, which tells which item sits in each facing (what catches a misplaced item) | Step 4 | Small (one ONNX file) | Item matching uses a color-and-shape baseline, which works but misses look-alike packaging |
| SKU-110K | 2,936 crowded shelf photos to measure how well Grounding DINO finds gaps at scale | Step 5 | 13.6 GB to download, about 3 GB kept | Everything else runs; you just don't get the at-scale gap number |

**Grounding DINO** needs PyTorch, torchvision and Hugging Face Transformers, kept out of the
lab's main install because PyTorch is large (about 565 MB installed on a Mac). The
`grounding-dino` extra adds them, and every Grounding DINO command below passes
`--extra grounding-dino` so uv keeps them installed:

```sh
uv sync --extra grounding-dino
```

The first run downloads the model, `IDEA-Research/grounding-dino-tiny` (Apache 2.0, about
700 MB), from Hugging Face into its usual cache. It runs on the Mac's GPU through PyTorch's
MPS backend (`--device cpu` to compare). `--model IDEA-Research/grounding-dino-base` is the
larger, slower version.

NVIDIA's own versions don't run here: the hosted NV Grounding DINO and Retail Object
Detection endpoints on build.nvidia.com are deprecated, and the TAO Grounding DINO model runs
only in TAO Toolkit or TensorRT.

**Retail Object Recognition** (optional). Each facing should hold one product. To check that
the product on the shelf is the right one, every detected product's crop is compared with the
facing's reference crop. This model, the one behind Metropolis Few-Shot Product Recognition,
turns each crop into an embedding for that comparison. Without it, the comparison uses a color
and shape signature:

```sh
uv run python exercises/04-shelf/fetch/retail_recognition.py
uv run python -m shelf inspect
```

It downloads `nvidia/tao/retail_object_recognition:deployable_v2.0` (a decrypted ONNX) from
NGC to `models/retail-object-recognition/`. `inspect` prints its tensors and marks the output
used as the embedding. The model is under NVIDIA's model EULA; read it on the NGC page first.

**SKU-110K** (optional). Supermarket Shelves has 45 photos, enough to show the planogram
check but not to say how good the detector is. SKU-110K's test split is 2,936 crowded shelf
photos with every product boxed; the `gaps` command (step 5) runs Grounding DINO over 100 of
them and scores how often it finds the empty shelf space the dataset's boxes show. It's for
academic and non-commercial use only, so its photos stay off the OISS site.

The archive is 13.6 GB and the script keeps about 3 GB (the test photos and the labels). The
script can stream it, but a long download can time out partway; downloading it first with
curl lets you resume where it stopped by running the same command again:

```sh
curl -L -C - -o ~/Downloads/SKU110K_fixed.tar.gz https://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz
uv run python exercises/04-shelf/fetch/sku110k.py --from ~/Downloads/SKU110K_fixed.tar.gz
```

The archive can go once the script says `done`.

## Run it

1. The planogram logic on its own, from the dataset's boxes (no model):

   ```sh
   uv run python -m shelf run --detector labels
   ```

2. The same five photos through Grounding DINO, recorded for Foxglove:

   ```sh
   uv run --extra grounding-dino python -m shelf run --detector grounding-dino --mcap
   ```

   Each photo's detections are kept under `out/04-shelf/cache/grounding-dino/`, so a rerun
   with the same settings doesn't run the model again. Shelves are dense, and the model
   gives at most 900 boxes a photo; if it misses products, try `--threshold 0.2 --min-score 0.2`
   or a different `--prompt` (classes split by ` . `).

3. The misplaced-item test: swap two facings' products in a copy of one photo (an edit of a
   published photo, not new footage) and check both get flagged. Pick two facings that hold
   products from `out/04-shelf/grounding-dino/reports/planogram.json` or the annotated image, for example:

   ```sh
   uv run --extra grounding-dino python -m shelf run --detector grounding-dino --swap sec-01-s1-f00 sec-01-s2-f03
   ```

4. Item matching with NVIDIA's embedding model instead of the color baseline:

   ```sh
   uv run --extra grounding-dino python -m shelf run --detector grounding-dino --embedder retail-recognition --provider coreml
   ```

5. Gap detection at scale on SKU-110K's test split (100 photos by default):

   ```sh
   uv run --extra grounding-dino python -m shelf gaps --detector grounding-dino --limit 100
   ```

Each run writes to `out/04-shelf/<detector>/` (`--out` picks another folder), laid out
like exercises 1-3:

- `oiss/`: the OISS output, OISS 0.3. `index.json` lists the days, and
  `lab-shelves/2026-11-17/` is the store day: `store-layout.json` (the planogram as OISS
  carries it), `shelf-observations.jsonl` and `evidence.jsonl`. The crops the Evidence
  records point to are in `lab-shelves/evidence/2026-11-17/`. The shelf records carry
  `provenance.sourceKind` `shelf_camera`, and the store layout `space_planning`.
- `reports/compliance.md`: in stock, low, out of stock and misplaced counts, detection
  precision and recall against the dataset's boxes, how often the reads agree with the same
  reads made from the dataset's boxes, and a list of exceptions.
- `reports/<photo>.jpg`: the annotated shelf: green in stock, amber low, red out of stock,
  purple misplaced, gray held back because the two looks disagreed. A `--swap` run adds
  `<photo>-swapped.jpg`.
- `reports/planogram.json`: the planogram with each facing's pixel region.
- `reports/gaps.md` and `gaps.json`: from the `gaps` command.
- `mcap/`: with `--mcap`, `shelves.mcap` and the Foxglove layout `shelves.layout.json`.
  `--mcap <folder>` records somewhere else.

Grounding DINO's detections are kept in `out/04-shelf/cache/`, shared by every output folder.

Check the records against the pinned OISS schemas:

```sh
uv run oiss-validate out/04-shelf/grounding-dino/oiss/lab-shelves/2026-11-17/store-layout.json out/04-shelf/grounding-dino/oiss/lab-shelves/2026-11-17/*.jsonl
```

## In Foxglove

Open `out/04-shelf/grounding-dino/mcap/shelves.mcap`, then import
`shelves.layout.json` from the same folder through the Layouts menu. It puts each
`shelf-cam-NN` image on the left with its products and facings (each facing outlined in its
status color) drawn over it, and the ShelfObservation records from
`/oiss/shelf_observations` on the right.

## In the OISS demo

Copy the day into a local OISS checkout to see the facings colored on the floor plan:

```sh
cp -R out/04-shelf/grounding-dino/oiss/lab-shelves <oiss>/web/public/data/
```

The demo's loader hasn't been tried on a store other than demo-001 yet, so treat this as an
experiment.

## What's not here yet

- The stretch from the plan: reading each price tag with Cosmos Reason as `tagPrice`, with
  `systemPrice` from the planogram file, to flag `price_mismatch`. NVIDIA's hosted Cosmos
  API is off for now.
- NV-CLIP, the obvious hosted embedding, is deprecated on build.nvidia.com, so item matching
  uses Retail Object Recognition locally, or the color baseline.
- Grounding DINO is tested in CI against a stand-in model, and was run end to end on a small
  randomly initialized one. It hasn't been run with the real weights yet; step 2 above is
  that first run.

## How the pieces fit

| File | What it does |
|---|---|
| `shelf/dataset.py` | Reads Supermarket Shelves (three label formats) and SKU-110K |
| `shelf/planogram.py` | Shelves, facings, capacity and items from the boxes; the StoreLayout record |
| `shelf/detectors.py` | Dataset boxes and Grounding DINO, with its detection cache |
| `shelf/embed.py` | Retail Object Recognition (ONNX) and the color baseline |
| `shelf/compliance.py` | Fill level, status, item match, the two-look rule |
| `shelf/edits.py` | The second look and the swap test |
| `shelf/records.py` | ShelfObservation and Evidence records, and the evidence crops |
| `shelf/pipeline.py` | The whole run, and the compliance report |
| `shelf/gaps.py`, `shelf/scale.py` | Gap finding, and the SKU-110K run |
| `shelf/recording.py`, `shelf/annotate.py` | MCAP for Foxglove, annotated images |
| `fetch/` | Gets Supermarket Shelves (from your download), SKU-110K and the recognition model |
| `tests/` | CI tests on a drawn test shelf and a stand-in Grounding DINO |

Everything for this exercise is in this folder. The shared OISS record writer is `lab/oiss/`.
