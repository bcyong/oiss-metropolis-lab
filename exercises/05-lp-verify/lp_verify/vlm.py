"""Ask a vision language model hosted by NVIDIA whether a flagged clip backs the alert.

The model sees evenly spaced, face-blurred frames from the clip, in order, tiled four to an
image in numbered 2x2 grids. It answers with one line of JSON: a yes or no verdict, a
confidence, a one-sentence reason about the item, and a point on the item in one of the frames. NVIDIA's hosted endpoint takes at most 12 images
in a request, so the grids let it see up to 48 frames, every frame of a RetailAction clip. The
call goes to NVIDIA's OpenAI-compatible endpoint (build.nvidia.com) with NVIDIA_API_KEY.

The default model is NVIDIA Nemotron 3 Nano Omni, the same one the OISS demo's second look
uses. NVIDIA_VISION_MODEL picks another, and a Cosmos model is given room to think before it
answers. VLM_BASE_URL points the call at any other OpenAI-compatible server instead, such as
llama.cpp, vLLM or an NVIDIA NIM running a model you host; VLM_API_KEY is its key, if it
needs one. NVIDIA_API_KEY only ever goes to NVIDIA.

Answers are cached under the output folder by a hash of the model, the prompt and the frames,
so a rerun costs nothing and the free endpoint's rate limit only bites once.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from lab.net import urlopen  # certifi's root certificates, so uv's Python on a Mac can verify HTTPS

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
GRID = 2  # frames per side of one request image
MAX_IMAGES = 12  # the most images NVIDIA's hosted endpoint takes in one request; 13 fail with a 422
MAX_FRAMES = MAX_IMAGES * GRID * GRID
# Pixels per frame in a grid. Counting takes on RetailAction, 320 beat 640 (11 of 15 verdicts right to 8).
CELL_WIDTH = 320
MODEL_NAMES = {
    DEFAULT_MODEL: "NVIDIA Nemotron 3 Nano Omni",
    "nvidia/cosmos3-nano-reasoner": "NVIDIA Cosmos 3 Nano Reasoner",
    "nvidia/cosmos-reason2-8b": "NVIDIA Cosmos Reason 2",
}

CONCEAL_PROMPT = (
    "These are {n} frames, in time order, from one store security camera clip. Faces are blurred on purpose.\n"
    "The frames are tiled four to an image in 2x2 grids, read left to right then top to bottom, and each frame's number is written in its top-left corner.\n"
    "Question: does a shopper take an item from the store's shelves or displays and put it into a pocket, bag or "
    "clothing, or otherwise out of sight, instead of into a basket, cart or their hand?\n"
    "Describe only what happens to the item. Never describe what any person looks like or wears, beyond naming "
    "where the item went (for example 'into a jacket pocket').\n"
    'Answer with one line of JSON and nothing after it, like {{"verdict": "yes", "confidence": 0.7, '
    '"reason": "A bottle is taken from the top shelf and put into a backpack.", "point": {{"frame": 5, "x": 0.42, "y": 0.61}}}}. '
    "verdict is yes or no. point marks the item in the frame (1 to {n}) where it shows best, with x and y "
    "as fractions of the frame's width and height; leave point out if there is no item to mark."
)

SWEEP_PROMPT = (
    "These are {n} frames, in time order, from a ceiling camera looking straight down at one shopper at a store shelf. "
    "Faces are blurred on purpose.\n"
    "The frames are tiled four to an image in 2x2 grids, read left to right then top to bottom, and each frame's number is written in its top-left corner.\n"
    "Question: how many separate items does the shopper take off the shelf in this clip? Count each item once. "
    "Items put back count as taken and then put back, so subtract them.\n"
    "Describe only what happens to the items, never what the shopper looks like.\n"
    'Answer with one line of JSON and nothing after it, like {{"takes": 3, "confidence": 0.7, '
    '"reason": "Three cans are taken from the same spot on the second shelf.", "point": {{"frame": 4, "x": 0.5, "y": 0.3}}}}. '
    "point marks the spot on the shelf the items came from, in the frame (1 to {n}) where it shows best, with x and y "
    "as fractions of the frame's width and height."
)


@dataclass
class Verdict:
    verdict: bool
    confidence: float
    reason: str
    model: str
    takes: int | None = None
    point: dict | None = None  # {"frame": sampled frame index (0-based), "x": 0-1, "y": 0-1}
    cached: bool = False

    def to_json(self) -> dict:
        return asdict(self)


Transport = Callable[[dict, str], dict]


def data_url(frame: np.ndarray, width: int = 640, quality: int = 80) -> str:
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("couldn't encode a frame as JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()


def tile(frames: list[np.ndarray], cell_width: int = CELL_WIDTH) -> list[np.ndarray]:
    """The frames in GRID x GRID grids, read left to right then top to bottom, each numbered from 1
    in its top-left corner. A last grid that isn't full is padded with black."""
    h, w = frames[0].shape[:2]
    size = (cell_width, round(h * cell_width / w))
    cells = []
    for i, frame in enumerate(frames):
        cell = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        for color, thickness in (((0, 0, 0), 6), ((255, 255, 255), 2)):
            cv2.putText(cell, str(i + 1), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, thickness, cv2.LINE_AA)
        cells.append(cell)
    per = GRID * GRID
    cells += [np.zeros_like(cells[0])] * (-len(cells) % per)
    return [
        np.vstack([np.hstack(cells[k + r * GRID : k + (r + 1) * GRID]) for r in range(GRID)])
        for k in range(0, len(cells), per)
    ]


def thinks(model: str) -> bool:
    return bool(re.search(r"cosmos", model, re.I))


def request_body(prompt: str, images: list[str], model: str) -> dict:
    content: list[dict] = [{"type": "text", "text": prompt}]
    content += [{"type": "image_url", "image_url": {"url": u}} for u in images]
    body: dict = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0.2, "top_p": 0.9, "stream": False}
    if thinks(model):
        body["max_tokens"] = 2048
    else:
        body["max_tokens"] = 500
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def http_transport(body: dict, key: str, retries: int = 4, base_url: str = NVIDIA_BASE_URL) -> dict:
    data = json.dumps(body).encode()
    headers = {"content-type": "application/json", "accept": "application/json"}
    if key:
        headers["authorization"] = f"Bearer {key}"
    for attempt in range(retries + 1):
        req = urllib.request.Request(f"{base_url}/chat/completions", data=data, method="POST", headers=headers)
        try:
            # A model on your own GPU can think for minutes over eight images.
            with urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(60, 5 * 2**attempt))
                continue
            detail = e.read()[:300].decode(errors="replace")
            raise RuntimeError(f"{body['model']} answered {e.code}: {detail}") from None
    raise RuntimeError("unreachable")


_ALLOWED_TEXT = re.compile(r"[^\w ,.;:'()%-]", re.U)
# Words about how a person looks. OISS Incidents describe what happened to an item, never the person.
APPEARANCE = re.compile(
    r"\b(man|woman|men|women|boy|girl|male|female|guy|lady|gentleman|old|young|elderly|teen\w*|"
    r"tall|short|heavy|thin|slim|skinny|fat|bald|beard\w*|mustache|hair\w*|blond\w*|brunette|skin|"
    r"white|black|brown|asian|hispanic|latino|wearing|dressed|glasses|tattoo\w*|"
    r"red|blue|green|yellow|grey|gray|pink|purple|orange|dark|light)\b",
    re.I,
)


def clean_reason(text: object, limit: int = 240) -> str:
    plain = re.sub(r"https?://\S+", "", str(text or ""))
    plain = re.sub(r"\s+", " ", _ALLOWED_TEXT.sub(" ", plain)).strip()
    if len(plain) > limit:
        plain = plain[: limit - 1].rsplit(" ", 1)[0] + "."
    return plain


def safe_summary(reason: str, fallback: str) -> str:
    """The VLM's reason for an Incident summary, unless it describes a person's appearance."""
    return fallback if not reason or APPEARANCE.search(reason) else reason


def parse(text: str, model: str, n_frames: int, min_takes: int | None = None) -> Verdict | None:
    answer = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.S)
    for raw in reversed(re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", answer)):
        try:
            v = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(v, dict):
            continue
        takes = None
        if min_takes is not None:
            try:
                takes = int(v["takes"])
            except (KeyError, TypeError, ValueError):
                continue
            verdict = takes >= min_takes
        else:
            word = str(v.get("verdict", "")).strip().lower()
            if word not in ("yes", "no"):
                continue
            verdict = word == "yes"
        try:
            conf = float(v.get("confidence", 0.6))
        except (TypeError, ValueError):
            conf = 0.6
        point = None
        p = v.get("point")
        if isinstance(p, dict):
            try:
                frame = int(p.get("frame", 1)) - 1
                x, y = float(p["x"]), float(p["y"])
                if 0 <= frame < n_frames and 0 <= x <= 1 and 0 <= y <= 1:
                    point = {"frame": frame, "x": round(x, 3), "y": round(y, 3)}
            except (KeyError, TypeError, ValueError):
                point = None
        return Verdict(verdict, round(max(0.0, min(1.0, conf)), 2), clean_reason(v.get("reason")) or "No reason given.", model, takes, point)
    return None


class Checker:
    """Asks the model about one clip's frames. mode is 'live', 'replay' (cache only) or 'off'."""

    def __init__(
        self, cache: Path, model: str | None = None, mode: str = "live", transport: Transport | None = None,
        key: str | None = None, base_url: str | None = None,
    ) -> None:
        self.model = model or os.environ.get("NVIDIA_VISION_MODEL") or DEFAULT_MODEL
        self.mode = mode
        self.cache = cache
        self.base_url = (base_url or os.environ.get("VLM_BASE_URL") or NVIDIA_BASE_URL).rstrip("/")
        self.transport = transport or functools.partial(http_transport, base_url=self.base_url)
        # Your NVIDIA key goes only to NVIDIA, never to a server someone else may run.
        nvidia = self.base_url == NVIDIA_BASE_URL
        self.key = key if key is not None else os.environ.get("NVIDIA_API_KEY" if nvidia else "VLM_API_KEY", "")
        if mode == "live" and transport is None and nvidia and not self.key:
            raise SystemExit("Set NVIDIA_API_KEY (a build.nvidia.com key), set VLM_BASE_URL for another server, or pass --vlm off or --vlm replay.")

    @property
    def server(self) -> str:
        """Where the model runs: build.nvidia.com, or the base URL of another server."""
        return "build.nvidia.com" if self.base_url == NVIDIA_BASE_URL else self.base_url

    @property
    def name(self) -> str:
        return MODEL_NAMES.get(self.model, self.model)

    @property
    def folder(self) -> str:
        """The run's folder under out/05-lp-verify/: the model's own name, or no-vlm with the VLM off."""
        if self.mode == "off":
            return "no-vlm"
        return re.sub(r"[^a-z0-9.]+", "-", self.model.rsplit("/", 1)[-1].lower()).strip("-.") or "vlm"

    def ask(self, prompt: str, frames: list[np.ndarray], min_takes: int | None = None) -> Verdict | None:
        if self.mode == "off":
            return None
        images = [data_url(g, width=GRID * CELL_WIDTH) for g in tile(frames)]
        # Another server's answers are its own, even under the same model name.
        server = [] if self.base_url == NVIDIA_BASE_URL else [self.base_url]
        digest = hashlib.sha256(json.dumps([self.model, prompt, images, *server]).encode()).hexdigest()[:24]
        path = self.cache / f"{digest}.json"
        hit = path.exists()
        if hit:
            reply = json.loads(path.read_text())
        elif self.mode == "replay":
            return None
        else:
            reply = self.transport(request_body(prompt, images, self.model), self.key)
            self.cache.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(reply))
        msg = ((reply.get("choices") or [{}])[0].get("message")) or {}
        verdict = parse(str(msg.get("content") or ""), self.model, len(frames), min_takes) or parse(
            str(msg.get("reasoning_content") or ""), self.model, len(frames), min_takes
        )
        if verdict is not None:
            verdict.cached = hit
        return verdict
