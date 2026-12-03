"""Intel's Video Summarization for Retail clips, with their text descriptions.

    VideoSumForRetailData/clips/<name>        short shopper clips
    VideoSumForRetailData/clips_anno.json     [{"video": "<name>", "conversations": [{"from": "gpt", "value": "..."}]}]

The description is the first "gpt" turn, as in Intel's own loader. The clips are CC BY-SA 4.0
and are NOT anonymized, so lp_verify blurs faces before a clip is sent anywhere or stored.
Intel's card also advises against using the set to detect theft directly, and none of its 16
descriptions shows an item being concealed. So every clip is an innocent control: it measures
how often the VLM raises a false alarm on ordinary shopping, never whether it catches a theft.
`python -m lp_verify inspect` prints each description so you can check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Clip:
    id: str
    video: Path
    description: str


def _description(entry: dict) -> str:
    for turn in entry.get("conversations") or []:
        if turn.get("from") == "gpt":
            return str(turn.get("value", "")).strip()
    return ""


def find_clips(root: Path) -> list[Clip]:
    """Every annotated clip under root (the unzipped VideoSumForRetailData folder or a parent)."""
    annos = sorted(root.rglob("clips_anno.json"))
    if not annos:
        return []
    anno = annos[0]
    clips_dir = anno.parent / "clips"
    out = []
    for entry in json.loads(anno.read_text()):
        name = Path(str(entry.get("video", ""))).name
        path = clips_dir / name
        if name and path.exists():
            out.append(Clip(Path(name).stem, path, _description(entry)))
    return sorted(out, key=lambda c: c.id)
