# Local Cosmos check

Runs NVIDIA Cosmos 3 Nano Reasoner on a local Linux machine and scores it on the ten shelf-camera frames that
the OISS demo's second look uses, so it can be compared with the model the live site uses today
(NVIDIA Nemotron 3 Nano Omni on NVIDIA's hosted API, 9 of 10 right).

This file is written for an agent with terminal access to the machine. Work through it in order and send
back the report described at the end.

## What's here

- **`frames/case-01.png` … `case-10.png`:** synthetic shelf-camera frames drawn from the OISS demo's simulated
  grocery store (seed 20261117, 2026-11-17), one for each facing where the shelf-scanning robot and a shelf
  camera disagreed about stock. The facing to judge is outlined in yellow.
- **`cases.json`:** for each frame, the item, how many units were really on the facing, the expected answer
  (`out_of_stock`, `low_stock` or `in_stock`) and the exact prompt the demo site sends.
- **`score.py`:** sends each frame and prompt to an OpenAI-compatible chat endpoint, reads the verdict the way
  the site does and scores it. Python 3 standard library only.

## The machine

Debian, two GeForce GTX 1070 Ti (8 GB each) and one GeForce GTX 1060 (3 GB). These are Pascal cards
(compute capability 6.1), which shapes every choice below:

- NVIDIA's own Cosmos container (NIM) won't run here: it needs one card with at least 23.1 GiB and compute
  capability 8.0 or later, and it doesn't pool memory across cards.
- The plan is llama.cpp with a community 4-bit GGUF of the Reasoner,
  [Hob-forge/Cosmos3-Nano-GGUF](https://huggingface.co/Hob-forge/Cosmos3-Nano-GGUF). It holds only the
  Reasoner's language and vision parts (Qwen3-VL architecture), not the video generator. Its card shows it
  working on a 12 GB RTX 5070 with Q4_K_M, the f16 vision projector and `-c 8192`. It is unofficial and
  nobody has reported it on Pascal yet.
- Use one 1070 Ti first. Split across both 1070 Tis only if it won't fit.
- Leave the 1060 out of every run. With 3 GB it can't hold the 4-bit model (about 5 GB) or even a useful share
  of it, and llama.cpp splits layers by default across every card it can see, so a run that can see the 1060
  may fail or slow down. Always set `CUDA_VISIBLE_DEVICES` to the 1070 Tis only, as the commands below do.
- Avoid the Hugging Face Transformers plus bitsandbytes route here: Pascal has no bf16, and recent PyTorch
  releases have been dropping Pascal builds.

## Ground rules

- Ask the owner before installing, replacing or removing an NVIDIA driver, and before any reboot.
- Keep llama-server bound to `127.0.0.1`. Nothing here needs an API key or a public port.
- Put everything under one working folder, such as `~/cosmos-check`, and record every command that changed
  the system.

## 1. Look before changing anything

```sh
cat /etc/os-release
nvidia-smi
nvidia-smi -L
nvcc --version || true
free -h
df -h ~
gcc --version | head -1; cmake --version | head -1; git --version; python3 --version
```

You need about 20 GB free on disk and a working `nvidia-smi` that lists all three cards. The 1060 should
show about 3 GB (3072 MiB) of memory; note its index so you can keep it out.

## 2. Driver and CUDA

If `nvidia-smi` already works, keep that driver. Otherwise, after asking the owner, install the Debian
`nvidia-driver` package from the non-free component and reboot.

GTX 10-series cards need a driver from the 580 branch or older and a CUDA 12.x toolkit. NVIDIA has said 580
is the last driver branch for Pascal, and CUDA 13 can no longer build code for it. Don't install CUDA 13.

For the toolkit, Debian's `nvidia-cuda-toolkit` package is fine if it is 12.x
(`apt-cache policy nvidia-cuda-toolkit`). If Debian only offers 11.x, install a `cuda-toolkit-12-*` package
from NVIDIA's Debian repository instead. Check with `nvcc --version`.

Also install the build tools: `sudo apt install build-essential cmake git curl python3`.

## 3. Build llama.cpp for Pascal

Qwen3-VL support is recent, so build from current `master`, not a distro package or an old release.

```sh
cd ~/cosmos-check
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
./build/bin/llama-server --version
```

Record the commit (`git rev-parse --short HEAD`).

## 4. Get the model

List the repository's files and pick the Q4_K_M model and the vision projector
(`mmproj-Cosmos3-Nano-VLM.f16.gguf`):

```sh
curl -s https://huggingface.co/api/models/Hob-forge/Cosmos3-Nano-GGUF | python3 -c 'import json,sys; [print(s["rfilename"]) for s in json.load(sys.stdin)["siblings"]]'
```

Download both into `~/cosmos-check/models` with `curl -L -o`, from
`https://huggingface.co/Hob-forge/Cosmos3-Nano-GGUF/resolve/main/<file>`. The Q4_K_M file is about 5 GB.
Get Q8_0 (about 8.8 GB) only for the optional run in step 7.

## 5. Start the server on one 1070 Ti

Find the index of a 1070 Ti in `nvidia-smi -L` (not the 1060), then:

```sh
cd ~/cosmos-check
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=<1070 Ti index> ./llama.cpp/build/bin/llama-server \
  -m models/<Q4_K_M file> --mmproj models/mmproj-Cosmos3-Nano-VLM.f16.gguf \
  -ngl 99 -c 8192 --jinja --host 127.0.0.1 --port 8080 --alias cosmos3-nano
```

Always pass `-c`: the model card warns that generation crawls without it. Wait for "server is listening",
then check `curl -s 127.0.0.1:8080/v1/models`.

If it runs out of memory, try these in order and note which one worked:

1. `-c 4096`
2. add `--no-mmproj-offload` to keep the vision projector on the CPU
3. both 1070 Tis: `CUDA_VISIBLE_DEVICES=<a>,<b>` and add `--tensor-split 1,1` (still not the 1060)

If it says the architecture is unknown, llama.cpp is too old: pull and rebuild.

## 6. Score it

Clone this repository on the machine and run from this folder:

```sh
cd ~/cosmos-check
git clone -b local-cosmos-check https://github.com/bcyong/oiss-metropolis-lab
cd oiss-metropolis-lab/local-cosmos
```

Then:

```sh
python3 score.py --limit 1 --label smoke      # one frame first
python3 score.py --label q4-1070ti            # all ten, with the model's own reasoning
python3 score.py --label q4-1070ti-nothink --no-think
```

While a run is going, note the peak memory of the card in `nvidia-smi`. Each run writes
`results/<label>.md` and `results/<label>.json`; the JSON keeps the end of each raw answer and llama.cpp's
token timings. The script exits non-zero below 7 of 10, which is a result to report, not a failure to fix.

If a frame times out, raise `--timeout`. If every answer is "no verdict", look at `raw` in the JSON: the model
may be running out of tokens while it reasons, so try `--max-tokens 4096`.

## 7. Optional: 8-bit across both 1070 Tis

If the 4-bit runs worked, run Q8_0 split across both 1070 Tis with `CUDA_VISIBLE_DEVICES=<a>,<b>` and
`--tensor-split 1,1`, leaving the 1060 out, and score it as
`q8-2x1070ti`, to see whether the 4-bit build lost accuracy.

## What to report back

- Debian version, driver version, CUDA version and llama.cpp commit.
- Which model files, which cards, the `llama-server` command that worked and any fallbacks it needed.
- Peak memory per card during a run.
- Each `results/*.md` table: how many of 10 were right, and the seconds per frame.
- Anything that failed, with the error.

Don't change `cases.json` or the prompts: the point is to compare with the live site on the same question.
