# Exercise 5: Loss prevention verification

- **Goal:** turn suspicious moments in store video into OISS `Incident` records a person can review, each
  with a face-blurred clip as `Evidence`, while keeping false alarms away from asset protection.
- **Key technologies:** [NVIDIA PeopleNet](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet), a TAO pretrained model from the NGC catalog, finds the faces to
  blur. [NVIDIA Nemotron 3 Nano Omni](https://build.nvidia.com/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning/modelcard) on build.nvidia.com verifies each alert, or an
  [NVIDIA Cosmos Reason](https://docs.nvidia.com/cosmos/latest/reason2/) model when available.
- **Metropolis counterpart:** the alerts flow in the Video Search and Summarization (VSS) blueprint, where
  computer vision triggers a VLM check.
- **Other libraries:** ONNX Runtime (Core ML or CUDA), OpenCV for blurring and clips, NumPy for pose
  features, the standard library's HTTP client for NVIDIA's OpenAI-compatible API, the Foxglove SDK for MCAP
  recordings, and the OISS validator.

Turn suspicious moments in store video into OISS `Incident` records a person can review, without
flooding asset protection with false alarms. Cheap rules flag candidates, a vision language model
(VLM) hosted by NVIDIA checks each one, and only the ones it backs become Incidents, each with a
face-blurred clip as `Evidence`. This is the shape of the alerts flow in NVIDIA's Video Search and
Summarization (VSS) blueprint, where computer vision triggers a VLM check in real time.

```text
PoseLift poses (no pixels)      -> reach-then-conceal rule -> precision and recall vs per-frame labels
                                   (tunes the trigger; writes no records)

Intel retail clips              -> every clip is a candidate (incidentType other)
RetailAction take labels        -> shelf sweep: 3+ takes at one spot (incidentType shelf_sweep),
                                   plus single-take clips mixed in as false alarms
   -> NVIDIA PeopleNet face and person boxes -> faces blurred in every frame
   -> 8 evenly spaced blurred frames -> NVIDIA Nemotron 3 Nano Omni (or Cosmos) on build.nvidia.com
   -> yes: Evidence (blurred clip, 90-day retention, asset protection and store manager)
           + Incident (status open, the VLM's confidence, a one-line summary of what happened to the item)
   -> no:  review-log.jsonl only, outside OISS
```

Every record goes into one OISS store day, `lab-lp` on 2026-11-24, at privacy class `restricted`.

## What you'll learn

- Designing a trigger to over-fire, and measuring it the way loss prevention does: recall first,
  because the VLM and a person remove false alarms but nothing recovers a missed concealment.
- Pose features that hold at any camera distance: everything is in torso lengths
  (`lp_verify/poselift.py`).
- Using a VLM as a verifier, not a detector: a narrow question, a structured answer, a point on the
  item, and the precision it buys over the trigger alone (`lp_verify/vlm.py`).
- Privacy by construction: faces are blurred before any frame is stored or sent to a hosted model,
  the summary never describes a person, and an Incident is a signal, not an accusation
  (`lp_verify/redact.py`, `lp_verify/faces.py`, `lp_verify/store.py`).
- Where OISS runs out: an Incident has no field for the trigger or the model's reasoning, so they
  go to `alerts.jsonl` beside the store day. OISS 0.3's Annotation, a `second_look` on the
  Incident, could carry the VLM's answer as its own record; this exercise doesn't write one yet.

## What's in this folder

- `lp_verify/`: the exercise's code, run as `python -m lp_verify`.
- `fetch/`: download scripts for the three datasets.
- `tests/`: the tests CI runs, on small clips the tests make themselves.

Downloads go to the repo's shared `data/` and `models/` folders and output to `out/05-lp-verify/`,
which git ignores, as in every exercise.

## Setup on your Mac

After the setup in the main README. Every command below runs from the repo root.
 Install ffmpeg so the blurred clips are
written as H.264 that a browser plays (`brew install ffmpeg`); without it they're MP4V.

### PeopleNet

The shared detector code in `lab/detectors/` runs it, and the model goes to `models/peoplenet/`,
so one download serves every exercise that uses it:

```sh
uv run python -m lab.detectors.fetch peoplenet
```

It uses the NGC CLI if you've set it up (`ngc config set`), and otherwise says where to download
the version by hand. PeopleNet is under the NVIDIA Open Model License; read it on PeopleNet's NGC page first.

### The datasets

```sh
uv run python exercises/05-lp-verify/fetch/intel_retail.py
uv run python exercises/05-lp-verify/fetch/retailaction.py --accept-license
uv run python exercises/05-lp-verify/fetch/poselift.py
```

- **Intel Video Summarization for Retail** (180 MB, CC BY-SA 4.0): short shopper clips with one
  written description each. Not anonymized: the card says the clips hold personally identifiable
  information, so keep them on your disk and never publish their frames. Intel's card also advises
  against using the set to detect theft directly; here the descriptions only grade the VLM.
- **RetailAction by Standard AI**: the script streams the test split and keeps the first 400 of its
  2,501 clips (`--limit` for more). Faces are already blurred. Its license allows use and derived
  work, asks you to credit Standard Cognition, include the license and keep its NOTICE text with
  anything you share, keep people deidentified, and get Standard's own license for commercial use
  past $10,000 in revenue. Using the data binds you to it, so read it on the dataset's page before
  you pass `--accept-license`.
- **PoseLift** (UNC Charlotte): poses and labels only, from a Google Drive folder that doesn't
  download from a script. Run the fetch script once to see the link, download the folder in your
  browser, unzip it into `data/poselift/`, and run the script again to check every file. The poses
  are Python pickles, which can run code when loaded, so the lab loads them with a restricted
  unpickler that accepts only plain data and NumPy arrays. Apache-2.0 per its repo; its README asks
  commercial users to contact the university.

Check what was found:

```sh
uv run python -m lp_verify inspect
```

It prints PeopleNet's tensors and the ONNX Runtime providers on your Mac, the clip counts, how each
Intel description was read (concealment or not), and how many RetailAction clips are shelf sweeps.

### Your NVIDIA API key

The VLM step calls build.nvidia.com's free, rate-limited endpoint. The key the OISS site uses works:

```sh
export NVIDIA_API_KEY=nvapi-...
```

The default model is NVIDIA Nemotron 3 Nano Omni, as in the OISS demo's second look. To try Cosmos
when NVIDIA serves it to your key:

```sh
export NVIDIA_VISION_MODEL=nvidia/cosmos3-nano-reasoner
```

## Run it

Tune the trigger on PoseLift first. No key or model needed:

```sh
uv run python -m lp_verify poselift
uv run python -m lp_verify poselift --reach 0.7 --conceal 0.55
```

Then a short verification run, to see everything line up:

```sh
uv run python -m lp_verify verify --limit 5 --controls 3 --provider coreml
```

And the full run, with a Foxglove recording:

```sh
uv run python -m lp_verify verify --provider coreml --mcap
```

On Linux with an NVIDIA GPU, PeopleNet runs with `--provider cuda` instead, after the CUDA setup in
the main README.

Answers are cached in `out/05-lp-verify/cache/vlm/`, so a rerun is free. `--vlm replay` uses only the
cache and `--vlm off` skips the VLM to show the trigger alone. `--blur people` blurs whole people
instead of faces and heads.

Validate the store day:

```sh
uv run oiss-validate out/05-lp-verify/nemotron-3-nano-omni-30b-a3b-reasoning/oiss/lab-lp/2026-11-24/store-layout.json out/05-lp-verify/nemotron-3-nano-omni-30b-a3b-reasoning/oiss/lab-lp/2026-11-24/*.jsonl
```

## What you get

Everything goes under `out/05-lp-verify/<vlm>/`, laid out as in exercises 1 to 3, where `<vlm>` is
the VLM model's name, such as `nemotron-3-nano-omni-30b-a3b-reasoning`, or `no-vlm` with `--vlm off`
(`--out` picks another folder). The run ends by printing where it wrote:

```
out/05-lp-verify/nemotron-3-nano-omni-30b-a3b-reasoning/
  oiss/          index.json and lab-lp/ (2026-11-24/ with the records, evidence/2026-11-24/ with the clips)
  reports/       report.md, feed.html, alerts.jsonl and review-log.jsonl
  mcap/          lp-verify.mcap and lp-verify.layout.json (with --mcap)
```

- `oiss/lab-lp/2026-11-24/`: the OISS 0.3 store day, `incidents.jsonl` and `evidence.jsonl` with
  the layout. Incidents and Evidence carry `loss_prevention` as their source kind.
- `oiss/lab-lp/evidence/2026-11-24/`: the blurred clips the Evidence records point to.
- `reports/report.md`: precision without the VLM (every candidate an Incident), with it, and its
  recall, per dataset.
- `reports/feed.html`: the alert feed. Each alert shows the blurred clip or frame, the trigger, the
  verdict, the reason and the Incident it became. Open it in a browser.
- `reports/alerts.jsonl` and `reports/review-log.jsonl`: every candidate with its trigger and the
  VLM's answer, and the ones it didn't back.
- `mcap/`: with `--mcap`, `/lp/frames` with the VLM's point on `/lp/point` and each alert on
  `/lp/alerts`. `--mcap` on its own records here, or give it a folder. In Foxglove, open the `.mcap`,
  then import the `.layout.json` beside it from the Layouts menu: the frames on the left, the alerts
  on the right.

`poselift` writes the trigger's own score to `out/05-lp-verify/poselift/reports/`:
`poselift-report.md` and `poselift-alerts.tsv`.

## Talking points

- The trigger is cheap and runs on every camera; the VLM runs only on what the trigger flags. That
  is the cost model of VSS alerts: a GPU-hungry model on a small fraction of the video.
- RetailAction's controls are a stand-in for a noisy detector. The report's two precision columns
  are the business case: how many reviews a store saves for each real incident it still catches.
- Only a person moves an Incident past `open`. A store's finding goes in a review Task whose
  `basedOn` names the Incident, as the OISS spec says, and the demo's loss prevention agent does that.
- The push-out rule from the plan, a path that leaves through the entrance without passing a
  checkout, needs exercise 3's ShopperPaths and comes with it.
