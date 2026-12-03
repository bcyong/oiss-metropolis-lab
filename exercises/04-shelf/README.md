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
- **Other libraries:** Grounding DINO (IDEA Research) as Hugging Face's ONNX export, with `tokenizers` for
  its prompt; ONNX Runtime (Core ML or CUDA) for both models, though Grounding DINO runs on the CPU on a
  Mac; OpenCV, NumPy, the Foxglove SDK for MCAP recordings, and the OISS validator.

```text
shelf photo (Supermarket Shelves, one gondola section per photo)
  -> planogram from the dataset's own boxes: shelves from price-tag rows, a facing per tag,
     capacity, a GS1 02 item number and a reference crop per facing
  -> two looks five minutes apart (the photo, then the same photo a little brighter)
  -> products and empty shelf space: Grounding DINO (open vocabulary) on ONNX Runtime, run on
     overlapping 800x800 tiles of the photo and put back together
  -> each facing: units over capacity = fillLevel, rounded to 5% -> status
  -> each unit's crop matched to the facings' reference crops: observedGtin vs planogramGtin
     (NVIDIA Retail Object Recognition embeddings, as in Few-Shot Product Recognition)
  -> reads that hold for both looks -> ShelfObservation, plus Evidence (crop of the facing)
     for every low, empty or misplaced read, in an OISS store day for store lab-shelves
```

In the OISS demo, this is the store's own fixed shelf cameras, which the demo describes as built
on Metropolis.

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

## Setup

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
| Grounding DINO | A real detector: finds products and empty shelf in the pixels, instead of reading the dataset's boxes | Steps 2 to 5 | About 720 MB (one ONNX file) | Only step 1 runs: the planogram logic on the dataset's own boxes |
| Retail Object Recognition | NVIDIA's product-matching model, which tells which item sits in each facing (what catches a misplaced item) | Step 4 | Small (one ONNX file) | Item matching uses a color-and-shape baseline, which works but misses look-alike packaging |
| SKU-110K | 2,936 crowded shelf photos to measure how well Grounding DINO finds gaps at scale | Step 5 | 13.6 GB to download, about 3 GB kept | Everything else runs; you just don't get the at-scale gap number |

**Grounding DINO** comes as an ONNX model, so it runs on ONNX Runtime like every other model in
the lab, with no PyTorch:

```sh
uv run python exercises/04-shelf/fetch/grounding_dino.py
```

It downloads Hugging Face's ONNX export of IDEA Research's `grounding-dino-tiny` (Apache 2.0,
about 720 MB) to `models/grounding-dino-tiny/`.

- **Where it runs:** with `--provider cuda` (or `cuda:1`) on an NVIDIA GPU, after the CUDA setup in the main README.
  Core ML can't build this model, so on a Mac it runs on the CPU and says so, even with `--provider coreml`.
  The Retail Object Recognition model below still uses Core ML.
- **Tiles:** the export takes a fixed 800x800 image. A whole shelf photo shrunk to that size leaves
  products too small to find: on the five photos below, Grounding DINO found almost nothing and every
  facing read out of stock. So each photo is cut into overlapping square tiles, `--tiles` across its
  short side (4 by default), and the boxes are put back together. A product cut off by a tile's edge is
  dropped, since the overlap gives the next tile all of it.
- **Time:** a tile takes about 1.1 s on an Apple silicon Mac's CPU, 0.4 s on a GTX 1070 and 0.6 s on a
  GTX 1060. Step 2's five photos, two looks each, take about 11 minutes on a Mac and 2 minutes on a
  GTX 1070 at the default 4 tiles.

NVIDIA's own versions don't run here: the hosted NV-Grounding-DINO and Retail Object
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
academic and non-commercial use only, so keep its photos off any public page.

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
   uv run python -m shelf run --detector grounding-dino --mcap
   ```

   Each photo's detections are kept under `out/04-shelf/cache/grounding-dino/`, so a rerun
   with the same settings doesn't run the model again. On an NVIDIA GPU add `--provider cuda`. If it
   misses products, try more tiles (`--tiles 6`) or a different `--prompt` (classes split by ` . `).

3. The misplaced-item test: swap two facings' products in a copy of one photo (an edit of a
   published photo, not new footage) and check both get flagged. Pick two facings that hold
   products from `out/04-shelf/grounding-dino/reports/planogram.json` or the annotated image, for example:

   ```sh
   uv run python -m shelf run --detector grounding-dino --swap sec-01-s1-f00 sec-01-s2-f03
   ```

4. Item matching with NVIDIA's embedding model instead of the color baseline:

   ```sh
   uv run python -m shelf run --detector grounding-dino --embedder retail-recognition --provider coreml
   ```

5. Gap detection at scale on SKU-110K's test split (100 photos by default):

   ```sh
   uv run python -m shelf gaps --detector grounding-dino --limit 100
   ```

Each run writes to `out/04-shelf/<detector>/` (`--out` picks another folder), laid out
like exercises 1 to 3:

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

## In the OISS Explorer

Open the [OISS Explorer](https://open-intelligent-store.netlify.app/explorer/), choose **Open a day
folder** and pick `out/04-shelf/grounding-dino/oiss/lab-shelves/`, which holds the store day and the
evidence crops. The records stay in your browser. The OISS demo replays only its own built-in day,
so a lab day doesn't open there yet.

## Results

Step 2's five photos (301 facings), run on a GTX 1070 with the color baseline for item matching. Status
agreement is how often a facing's status matches the same read made from the dataset's own boxes. The
same default run on an Apple silicon Mac, with Retail Object Recognition on Core ML, took 11 minutes and
agreed on 0.82.

| Tiles | Threshold | Detection precision | Recall | F1 | Status agreement | GTX 1070 |
|---|---|---|---|---|---|---|
| whole photo, the earlier PyTorch version | 0.3 | 0.0 | 0.0 | 0.0 | 0.07 | |
| 4 (default) | 0.15 | 0.61 | 0.41 | 0.49 | 0.80 | 2 min |
| 5 | 0.15 | 0.63 | 0.50 | 0.56 | 0.81 | 3 min |
| 6 | 0.15 | 0.64 | 0.59 | 0.62 | 0.86 | 4 min |
| 4 | 0.1 | 0.56 | 0.55 | 0.56 | 0.54 | 2 min |
| 4 | 0.2 | 0.65 | 0.28 | 0.39 | 0.69 | 2 min |

- **More tiles find more products**, at the cost of time: 6 tiles is the best here, and worth it on a GPU.
- **A lower threshold finds more products but reads worse.** At 0.1, the model also calls much of the
  shelf "empty shelf", and those boxes turn stocked facings out of stock.
- **ONNX and PyTorch agree.** On the same tiles, the ONNX export finds every box the PyTorch model
  finds (mean IoU 0.95 to 0.99), plus a few more just above the threshold.

## Not included

- Price checks: reading each shelf tag with a Cosmos Reason model as `tagPrice`, with
  `systemPrice` from the planogram file, to flag `price_mismatch`. NVIDIA's hosted Cosmos
  API is off for now.
- NV-CLIP, the obvious hosted embedding, is deprecated on build.nvidia.com, so item matching
  uses Retail Object Recognition locally, or the color baseline.
- Grounding DINO finds about 4 in 10 of the dataset's products at the default settings (recall 0.41,
  precision 0.61), and more with more tiles (see Results). The facing statuses hold up better than
  that, since a facing needs only some of its units found, but a better detector would help.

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
| `fetch/` | Gets Supermarket Shelves (from your download), SKU-110K, Grounding DINO and the recognition model |
| `tests/` | CI tests on a drawn test shelf and a stand-in Grounding DINO |

Everything for this exercise is in this folder. The shared OISS record writer is `lab/oiss/`.
