"""Turn captions and questions into vectors.

NvidiaEmbedder calls NVIDIA's hosted NeMo Retriever embedding model, which embeds a stored
caption and a question differently (input_type passage or query), as retrieval models do.
HashingEmbedder needs no network or model: it hashes words and word pairs into a fixed-size
vector. It is what CI uses, and it works offline, but it only matches shared words.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from . import nvidia


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], kind: str) -> np.ndarray: ...  # kind: passage or query


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.where(norms == 0, 1, norms)).astype(np.float32)


_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the of to in on at and or is are was were be been it its this that with for from by as into".split())


def _stem(w: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        words = [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP]
        v = np.zeros(self.dim, np.float32)
        for term in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
            h = int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        return v

    def embed(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return _normalize(np.stack([self._vector(t) for t in texts]))


class NvidiaEmbedder:
    def __init__(self, model: str = nvidia.EMBED_MODEL, batch: int = 32) -> None:
        nvidia.api_key()
        self.name = model
        self.batch = batch

    def embed(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            part = [t or " " for t in texts[i : i + self.batch]]
            reply = nvidia.post(
                "/embeddings",
                {"model": self.name, "input": part, "input_type": kind, "encoding_format": "float", "truncate": "END"},
            )
            rows += [d["embedding"] for d in sorted(reply["data"], key=lambda d: d["index"])]
        return _normalize(np.asarray(rows, np.float32)) if rows else np.zeros((0, 1), np.float32)


def embedder_named(name: str) -> Embedder:
    """The embedder an index was built with, from the name stored in it."""
    if name.startswith("hashing-"):
        return HashingEmbedder(int(name.split("-", 1)[1]))
    return NvidiaEmbedder(name)
