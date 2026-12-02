"""Join per-camera tracklets into one anonymous track per person, on the floor plan.

This mirrors the clustering stage of NVIDIA's Multi-Camera Tracking microservice:

1. Georeference: every tracklet's foot points go to the floor through its camera's
   homography, so tracklets from different cameras share one frame, in meters.
2. Score each pair of tracklets that could be the same person:
   - seen at the same time by two cameras: the median floor distance while both see them;
   - one ends and the other starts soon after (a hand-off between cameras, or a broken
     track in one camera): the jump, against how far a person can walk in the gap;
   - and, when there are embeddings, how different they look (1 - cosine similarity).
3. Cluster greedily from the cheapest pair, with two constraints a person can't break:
   one camera never sees the same person twice at the same moment, and any two tracklets
   of a cluster seen at the same time must agree on where the person is.
4. Fuse each cluster into one floor track: the mean of its tracklets' points per frame,
   with short hand-off gaps filled by straight lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tracker import Tracklet


@dataclass(frozen=True)
class Settings:
    fps: float = 30.0
    gate_m: float = 1.0  # two cameras' views of one person agree this closely
    min_overlap_s: float = 0.5
    max_gap_s: float = 3.0  # longest hand-off gap
    walk_mps: float = 2.0  # fastest walk across a gap
    appearance_weight: float = 0.5  # used only when tracklets have embeddings
    max_cost: float = 0.6
    min_track_s: float = 0.5
    smooth_s: float = 0.5  # moving average over the fused floor track


@dataclass
class Piece:
    """One tracklet on the floor."""

    tracklet: Tracklet
    frames: np.ndarray
    xy: np.ndarray  # world meters, one row per frame
    embedding: np.ndarray | None = None

    @property
    def camera(self) -> int:
        return self.tracklet.camera


@dataclass
class GlobalTrack:
    id: int
    pieces: list[Piece]
    frames: np.ndarray
    xy: np.ndarray
    seen_by: np.ndarray  # cameras seeing the person at each frame (0 where filled in)
    confidence: float

    @property
    def cameras(self) -> list[int]:
        return sorted({p.camera for p in self.pieces})


def _smooth(xy: np.ndarray, k: int = 5) -> np.ndarray:
    if len(xy) < k:
        return xy
    pad = k // 2
    padded = np.pad(xy, ((pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k, axis=0)
    return np.median(windows, axis=-1)


def make_piece(tracklet: Tracklet, xy: np.ndarray, embedding: np.ndarray | None = None) -> Piece:
    frames, _ = tracklet.arrays()
    ok = np.all(np.isfinite(xy), axis=1)
    return Piece(tracklet, frames[ok], _smooth(xy[ok]), embedding)


def _overlap(a: Piece, b: Piece) -> tuple[np.ndarray, np.ndarray]:
    _, ia, ib = np.intersect1d(a.frames, b.frames, assume_unique=True, return_indices=True)
    return ia, ib


def pair_cost(a: Piece, b: Piece, s: Settings) -> float | None:
    """Cost of a and b being the same person, or None if they can't be."""
    if not len(a.frames) or not len(b.frames):
        return None
    ia, ib = _overlap(a, b)
    if len(ia):
        if a.camera == b.camera or len(ia) < s.min_overlap_s * s.fps * _density(a):
            return None
        d = float(np.median(np.linalg.norm(a.xy[ia] - b.xy[ib], axis=1)))
        if d > s.gate_m:
            return None
        spatial = d / s.gate_m
    else:
        first, second = (a, b) if a.frames[-1] < b.frames[0] else (b, a)
        gap = (second.frames[0] - first.frames[-1]) / s.fps
        if gap <= 0 or gap > s.max_gap_s:
            return None
        allowed = s.gate_m + s.walk_mps * gap
        d = float(np.linalg.norm(second.xy[0] - first.xy[-1]))
        if d > allowed:
            return None
        spatial = min(1.0, d / allowed + 0.2)  # a hand-off is less certain than a shared view
    if a.embedding is not None and b.embedding is not None and s.appearance_weight > 0:
        look = float(np.clip(1.0 - a.embedding @ b.embedding, 0.0, 1.0))
        return (1 - s.appearance_weight) * spatial + s.appearance_weight * look
    return spatial


def _density(p: Piece) -> float:
    """Fraction of frames a piece has (1 unless the run was strided)."""
    span = p.frames[-1] - p.frames[0] + 1
    return len(p.frames) / span if span > 0 else 1.0


class _Clusters:
    def __init__(self, pieces: list[Piece], s: Settings) -> None:
        self.pieces = pieces
        self.s = s
        self.members = {i: [i] for i in range(len(pieces))}
        self.root = list(range(len(pieces)))
        self.costs: dict[int, list[float]] = {i: [] for i in range(len(pieces))}

    def find(self, i: int) -> int:
        while self.root[i] != i:
            self.root[i] = self.root[self.root[i]]
            i = self.root[i]
        return i

    def compatible(self, a: int, b: int) -> bool:
        for i in self.members[a]:
            for j in self.members[b]:
                p, q = self.pieces[i], self.pieces[j]
                ia, ib = _overlap(p, q)
                if not len(ia):
                    continue
                if p.camera == q.camera:
                    return False
                if np.median(np.linalg.norm(p.xy[ia] - q.xy[ib], axis=1)) > 1.5 * self.s.gate_m:
                    return False
        return True

    def merge(self, i: int, j: int, cost: float) -> bool:
        a, b = self.find(i), self.find(j)
        if a == b or not self.compatible(a, b):
            return False
        self.root[b] = a
        self.members[a] += self.members.pop(b)
        self.costs[a] += self.costs.pop(b) + [cost]
        return True


def cluster(pieces: list[Piece], s: Settings = Settings()) -> list[tuple[list[int], list[float]]]:
    """Group piece indices into people. Returns (indices, costs of the links that joined them) per person."""
    pairs = []
    order = sorted(range(len(pieces)), key=lambda i: pieces[i].frames[0] if len(pieces[i].frames) else 0)
    for n, i in enumerate(order):
        for j in order[n + 1 :]:
            if len(pieces[j].frames) and len(pieces[i].frames) and pieces[j].frames[0] > pieces[i].frames[-1] + s.max_gap_s * s.fps:
                break
            c = pair_cost(pieces[i], pieces[j], s)
            if c is not None and c <= s.max_cost:
                pairs.append((c, i, j))
    pairs.sort()
    groups = _Clusters(pieces, s)
    for c, i, j in pairs:
        groups.merge(i, j, c)
    return [(sorted(m), groups.costs[root]) for root, m in sorted(groups.members.items())]


def fuse(pieces: list[Piece], s: Settings = Settings()) -> list[GlobalTrack]:
    """Cluster pieces into people and build one floor track each, numbered by start time."""
    tracks = []
    for members, link_costs in cluster(pieces, s):
        ps = [pieces[i] for i in members if len(pieces[i].frames)]
        if not ps:
            continue
        frames = np.unique(np.concatenate([p.frames for p in ps]))
        total = np.zeros((len(frames), 2))
        count = np.zeros(len(frames))
        for p in ps:
            idx = np.searchsorted(frames, p.frames)
            total[idx] += p.xy
            count[idx] += 1
        xy = _average(frames, total / count[:, None], int(s.smooth_s * s.fps))
        frames, xy, count = _fill_gaps(frames, xy, count, int(s.max_gap_s * s.fps), _step(ps))
        if (frames[-1] - frames[0] + 1) / s.fps < s.min_track_s:
            continue
        # Confidence: how cheaply the pieces joined. A person only one camera saw gets 0.5.
        conf = float(np.clip(1.0 - np.mean(link_costs), 0.05, 0.99)) if link_costs else 0.5
        tracks.append(GlobalTrack(0, ps, frames, xy, count.astype(int), round(conf, 2)))
    tracks.sort(key=lambda t: (t.frames[0], t.xy[0, 0]))
    for n, t in enumerate(tracks, 1):
        t.id = n
    return tracks


def _average(frames: np.ndarray, xy: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average over a window of video frames, so strided runs smooth the same span."""
    if window <= 1 or len(xy) < 3:
        return xy
    out = np.empty_like(xy)
    lo = np.searchsorted(frames, frames - window // 2, side="left")
    hi = np.searchsorted(frames, frames + window // 2, side="right")
    csum = np.vstack([np.zeros((1, 2)), np.cumsum(xy, axis=0)])
    out = (csum[hi] - csum[lo]) / (hi - lo)[:, None]
    return out


def _step(ps: list[Piece]) -> int:
    diffs = np.concatenate([np.diff(p.frames) for p in ps if len(p.frames) > 1] or [np.array([1])])
    return max(1, int(np.median(diffs)))


def _fill_gaps(frames: np.ndarray, xy: np.ndarray, count: np.ndarray, max_gap: int, step: int):
    """Fill gaps up to max_gap frames with straight lines, at the run's frame step."""
    out_f, out_xy, out_c = [frames[:1]], [xy[:1]], [count[:1]]
    for k in range(1, len(frames)):
        gap = frames[k] - frames[k - 1]
        if step < gap <= max_gap:
            fill = np.arange(frames[k - 1] + step, frames[k], step)
            w = ((fill - frames[k - 1]) / gap)[:, None]
            out_f.append(fill)
            out_xy.append(xy[k - 1] * (1 - w) + xy[k] * w)
            out_c.append(np.zeros(len(fill)))
        out_f.append(frames[k : k + 1])
        out_xy.append(xy[k : k + 1])
        out_c.append(count[k : k + 1])
    return np.concatenate(out_f), np.concatenate(out_xy), np.concatenate(out_c)
