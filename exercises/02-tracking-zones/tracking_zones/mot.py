"""Tracking scores against ground truth: CLEAR MOT (MOTA, MOTP) and IDF1, on the floor.

The standard multi-object tracking metrics, computed on floor positions with a distance
threshold in meters rather than box overlap, since the lab tracks shoppers on the floor
plan:

  MOTA  1 - (misses + false positives + identity switches) / ground-truth points.
        A tracker that finds everyone but swaps ids still loses points.
  MOTP  mean distance of the matched points, in meters.
  IDF1  how much of each true shopper's time is covered by one consistent track id,
        from a single best one-to-one pairing of true and lab ids over the whole clip.
        This is the score that matters for dwell and wait times.

CLEAR MOT matching follows Bernardin and Stiefelhagen (2008): a match from the last
frame is kept while it stays within the threshold, the rest are paired by minimum
distance, and a true shopper matched to a different lab id than before is an identity
switch.
"""

from __future__ import annotations

import numpy as np

from .assignment import linear_sum_assignment, match


def score(truth_xy: np.ndarray, present_t: np.ndarray, lab_xy: np.ndarray, present_l: np.ndarray, threshold: float = 0.75) -> dict:
    """truth_xy (T, F, 2) with present_t (T, F); lab_xy (L, F, 2) with present_l (L, F)."""
    T, F = present_t.shape
    L = present_l.shape[0]
    last: dict[int, int] = {}  # truth row -> lab row it was last matched to
    current: dict[int, int] = {}
    misses = fps_ = switches = matches = 0
    dists: list[float] = []
    pair_frames = np.zeros((T, L), int)  # frames each pair is within the threshold, for IDF1

    for f in range(F):
        ts = np.nonzero(present_t[:, f])[0]
        ls = np.nonzero(present_l[:, f])[0]
        if len(ts) and len(ls):
            d = np.linalg.norm(truth_xy[ts, f][:, None, :] - lab_xy[ls, f][None, :, :], axis=2)
            close = d <= threshold
            for a, b in zip(*np.nonzero(close)):
                pair_frames[ts[a], ls[b]] += 1
        else:
            d = np.zeros((len(ts), len(ls)))
        pos_t = {t: i for i, t in enumerate(ts)}
        pos_l = {h: j for j, h in enumerate(ls)}
        kept = {}
        for t, h in current.items():
            if t in pos_t and h in pos_l and d[pos_t[t], pos_l[h]] <= threshold:
                kept[t] = h
        free_t = [t for t in ts if t not in kept]
        free_l = [h for h in ls if h not in kept.values()]
        if free_t and free_l:
            sub = d[np.ix_([pos_t[t] for t in free_t], [pos_l[h] for h in free_l])]
            pairs, _, _ = match(sub, threshold)
            for a, b in pairs:
                kept[free_t[a]] = free_l[b]
        for t, h in kept.items():
            if t in last and last[t] != h:
                switches += 1
            last[t] = h
            dists.append(float(d[pos_t[t], pos_l[h]]))
        matches += len(kept)
        misses += len(ts) - len(kept)
        fps_ += len(ls) - len(kept)
        current = kept

    n_truth = int(present_t.sum())
    n_lab = int(present_l.sum())
    idtp = 0
    if T and L:
        rows, cols = linear_sum_assignment(-pair_frames.astype(float))
        idtp = int(pair_frames[rows, cols].sum())
    return {
        "truthPoints": n_truth,
        "labPoints": n_lab,
        "truthShoppers": int(present_t.any(axis=1).sum()),
        "labTracks": int(present_l.any(axis=1).sum()),
        "matches": matches,
        "misses": misses,
        "falsePositives": fps_,
        "idSwitches": switches,
        "MOTA": round(1 - (misses + fps_ + switches) / n_truth, 3) if n_truth else None,
        "MOTP": round(float(np.mean(dists)), 3) if dists else None,
        "IDF1": round(2 * idtp / (n_truth + n_lab), 3) if n_truth + n_lab else None,
        "threshold": threshold,
    }
