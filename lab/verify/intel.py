"""Intel's Video Summarization for Retail clips, with their text descriptions.

    VideoSumForRetailData/clips/<name>        short shopper clips
    VideoSumForRetailData/clips_anno.json     [{"video": "<name>", "conversations": [{"from": "gpt", "value": "..."}]}]

The description is the first "gpt" turn, as in Intel's own loader. The clips are CC BY-SA 4.0
and are NOT anonymized, so lab.verify blurs faces before a clip is sent anywhere or stored.
Intel's card also advises against using the set to detect theft directly; here it only
measures whether the VLM's verdict agrees with a human-written description.

Ground truth comes from the description: a clip counts as concealment when its description
says an item went into a pocket, bag, clothing or out of sight. The words are in CONCEAL, and
`python -m lab.verify inspect` prints how each clip was read so you can check them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

CONCEAL = re.compile(
    r"\b(conceal\w*|hid(e|es|ing|den)?|pocket\w*|stuff\w*|tuck\w*|slip\w*|"
    r"under (his|her|their) (shirt|jacket|coat|hoodie|sweater)|into (his|her|their|a) (bag|backpack|purse|jacket|coat)|"
    r"shoplift\w*|steal\w*|stole\w*|theft)\b",
    re.I,
)
NEGATED = re.compile(r"\b(no|not|without|never)\b[^.]{0,40}\b(conceal|hid|pocket|steal|stole|theft|shoplift)", re.I)


@dataclass(frozen=True)
class Clip:
    id: str
    video: Path
    description: str

    @property
    def concealment(self) -> bool:
        return bool(CONCEAL.search(self.description)) and not NEGATED.search(self.description)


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
