"""NVIDIA's hosted API (build.nvidia.com): the OpenAI-style chat and embeddings endpoints.

The key is your NVIDIA_API_KEY from build.nvidia.com. Free endpoints are rate limited, so calls
retry on 429 with a back-off. Nothing here uses a paid service.
"""

from __future__ import annotations

import os
import re
import time

import httpx

from lab.net import ssl_context

BASE_URL = os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")

# The same models the OISS demo uses: Nemotron 3 Nano Omni for its second look at shelf photos
# (NVIDIA has switched the hosted Cosmos Reason API off), Nemotron 3 Ultra for Ask the store.
VISION_MODEL = os.environ.get("NVIDIA_VISION_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
ANSWER_MODEL = os.environ.get("NVIDIA_ANSWER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
# llama-3.2-nv-embedqa-1b-v2 reached its end of life on 2026-05-18; this is its 1B successor.
EMBED_MODEL = os.environ.get("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")


class MissingKey(RuntimeError):
    """An ordinary error, not SystemExit, so the MCP server reports it to the model as a tool error."""


def api_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        raise MissingKey("Set NVIDIA_API_KEY to your build.nvidia.com key.")
    return key


def post(path: str, body: dict, timeout: float = 120.0, tries: int = 5) -> dict:
    headers = {"Authorization": f"Bearer {api_key()}", "Accept": "application/json"}
    delay = 2.0
    for attempt in range(tries):
        r = httpx.post(f"{BASE_URL}{path}", json=body, headers=headers, timeout=timeout, verify=ssl_context())
        if r.status_code in (429, 502, 503, 504) and attempt < tries - 1:
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"{body.get('model')} {path} -> HTTP {r.status_code}: {r.text[:300]}")
        return r.json()
    raise RuntimeError(f"{body.get('model')} {path}: still rate limited after {tries} tries")


_THINK = re.compile(r"<think>.*?</think>", re.S)


def answer_text(reply: dict) -> str:
    """The model's answer without any reasoning it thought out loud."""
    msg = (reply.get("choices") or [{}])[0].get("message") or {}
    text = msg.get("content") or ""
    text = _THINK.sub(" ", text)
    if "</think>" in text:  # an unopened think block: keep what follows it
        text = text.split("</think>")[-1]
    return text.strip()
