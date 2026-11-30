"""Caption each chunk with a hosted NVIDIA vision language model.

VSS's dense captioning step: a VLM watches each chunk and writes what happened in it. The prompt
asks about store conditions (how busy, lines, shoppers handling merchandise, shelf gaps, spills,
staff) and never about what a shopper looks like, the same line Ask the store holds. A filter
then drops any sentence that still describes appearance, so a model that strays can't put it
in the index.
"""

from __future__ import annotations

import base64
import re
from typing import Protocol

from . import nvidia
from .chunks import Chunk

PROMPT = """These are {n} frames from a {seconds:.0f}-second clip from a store camera, at {offsets} seconds into the clip.
Describe what happens, for a store operations team searching hours of video:
- how busy the area is, with a rough count of people
- lines or waiting at a checkout or counter
- what shoppers do with merchandise: pick up, look at, put in a cart or basket, put back on the shelf, put in a bag or pocket
- carts, baskets, empty shelf space, spills or obstructions, staff at work
Never describe what any person looks like: no clothing, hair, skin, age, gender, build or other identifying detail. Say "a shopper", "two shoppers" or "an associate".
Reply with two to four plain sentences and nothing else."""

# A sentence that matches is dropped from the caption before it is stored.
APPEARANCE = re.compile(
    r"\b(wear(s|ing)?|dressed|shirt|t-shirt|jacket|coat|hoodie|sweater|dress|skirt|jeans|pants|shorts|hat|cap|"
    r"hair|haired|bald|beard|skin|complexion|tattoo|glasses|sunglasses|man|men|woman|women|boy|girl|male|female|"
    r"gentleman|lady|elderly|teen(ager)?|blond(e)?|brunette|tall|heavyset|slim|ethnic\w*)\b",
    re.I,
)


def scrub_appearance(text: str) -> tuple[str, int]:
    """Drop sentences that describe a person's appearance. Returns the text and how many were dropped."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [s for s in sentences if s and not APPEARANCE.search(s)]
    return " ".join(kept).strip(), len([s for s in sentences if s]) - len(kept)


class Captioner(Protocol):
    name: str

    def caption(self, chunk: Chunk) -> str: ...


class NvidiaCaptioner:
    """A vision model on build.nvidia.com, Nemotron 3 Nano Omni unless NVIDIA_VISION_MODEL says otherwise."""

    def __init__(self, model: str = nvidia.VISION_MODEL) -> None:
        nvidia.api_key()
        self.name = model

    def caption(self, chunk: Chunk) -> str:
        seconds = (chunk.end - chunk.start).total_seconds()
        offsets = ", ".join(f"{o:g}" for o in chunk.keyframe_offsets)
        content = [{"type": "text", "text": PROMPT.format(n=len(chunk.keyframes), seconds=seconds, offsets=offsets)}]
        for jpg in chunk.keyframes:
            url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
            content.append({"type": "image_url", "image_url": {"url": url}})
        reply = nvidia.post(
            "/chat/completions",
            {"model": self.name, "messages": [{"role": "user", "content": content}], "temperature": 0.2, "max_tokens": 2048},
        )
        return nvidia.answer_text(reply)


class NoCaptioner:
    """No VLM: the chunk is still indexed by its people counts and found by time and camera."""

    name = "none"

    def caption(self, chunk: Chunk) -> str:
        return ""
