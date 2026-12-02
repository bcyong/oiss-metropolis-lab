"""Fetch Grounding DINO, as ONNX, from Hugging Face for exercise 4.

    uv run python exercises/04-shelf/fetch/grounding_dino.py

  onnx-community/grounding-dino-tiny-ONNX
      Hugging Face's ONNX export of IDEA Research's grounding-dino-tiny (Apache 2.0): the model
      in full precision (about 720 MB) and the text tokenizer it was trained with. It runs on
      ONNX Runtime, so it needs no PyTorch.

The files go to models/grounding-dino-tiny/, which git ignores.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[3]
REPO = "onnx-community/grounding-dino-tiny-ONNX"
FILES = ["onnx/model.onnx", "tokenizer.json", "config.json", "preprocessor_config.json"]
DEST = ROOT / "models" / "grounding-dino-tiny"


def main() -> None:
    for name in FILES:
        path = Path(hf_hub_download(REPO, name, local_dir=DEST))
        print(f"  models/grounding-dino-tiny/{name}  {path.stat().st_size / 1e6:.1f} MB")
    print("next: uv run python -m shelf run --detector grounding-dino")


if __name__ == "__main__":
    main()
