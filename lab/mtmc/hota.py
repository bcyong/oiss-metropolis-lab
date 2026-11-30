"""HOTA on floor positions, as the AI City Challenge 2024 scores multi-camera tracking.

The challenge's evaluator (MTMC_Tracking_2024/eval in the dataset, built on TrackEval)
matches each frame's predicted people to the ground truth by floor distance: similarity
is 1 - distance / 2 m, and zero beyond 2 m. HOTA then balances finding people (DetA)
against keeping one id per person (AssA), averaged over similarity thresholds from 0.05
to 0.95. This is the same algorithm as TrackEval's HOTA, written out in numpy so it runs
without the evaluator; `python -m lab.mtmc run` also writes files for the official one.

Input for both sides: an (N, 4) array of frame, id, x, y in world meters, one row per
person per frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.99, 0.05)
ZERO_DISTANCE_M = 2.0
EPS = np.finfo(float).eps


@dataclass(frozen=True)
class Score:
    hota: float
    deta: float
    assa: float
    loca: float
    gt_ids: int
    pred_ids: int
    frames: int

    def line(self) -> str:
        return (
            f"HOTA {100 * self.hota:.1f}  DetA {100 * self.deta:.1f}  AssA {100 * self.assa:.1f}  "
            f"LocA {100 * self.loca:.1f}  ({self.gt_ids} people in the ground truth, {self.pred_ids} tracks, {self.frames} frames)"
        )


def _by_frame(rows: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    rows = np.asarray(rows, dtype=float).reshape(-1, 4)
    out = {}
    order = np.argsort(rows[:, 0], kind="stable")
    rows = rows[order]
    frames, starts = np.unique(rows[:, 0].astype(int), return_index=True)
    for f, a, b in zip(frames, starts, list(starts[1:]) + [len(rows)]):
        out[int(f)] = (rows[a:b, 1].astype(int), rows[a:b, 2:4])
    return out


def dedupe(rows: np.ndarray) -> np.ndarray:
    """One row per (frame, id), keeping the first, as the challenge's evaluator does."""
    rows = np.asarray(rows, dtype=float).reshape(-1, 4)
    _, idx = np.unique(rows[:, :2].astype(np.int64), axis=0, return_index=True)
    return rows[np.sort(idx)]


def hota(truth: np.ndarray, pred: np.ndarray, frames: np.ndarray | None = None) -> Score:
    """Score predicted tracks against ground truth. frames limits the frames scored."""
    gt, tr = _by_frame(dedupe(truth)), _by_frame(dedupe(pred))
    all_frames = np.asarray(sorted(set(gt) | set(tr)) if frames is None else sorted(set(map(int, frames))))
    gt_ids = np.unique(np.concatenate([gt[f][0] for f in all_frames if f in gt] or [np.zeros(0, int)]))
    tr_ids = np.unique(np.concatenate([tr[f][0] for f in all_frames if f in tr] or [np.zeros(0, int)]))
    gmap = {v: i for i, v in enumerate(gt_ids)}
    tmap = {v: i for i, v in enumerate(tr_ids)}
    empty = (np.zeros(0, int), np.zeros((0, 2)))

    steps = []
    for f in all_frames:
        g_ids, g_xy = gt.get(f, empty)
        t_ids, t_xy = tr.get(f, empty)
        gi = np.array([gmap[v] for v in g_ids], dtype=int)
        ti = np.array([tmap[v] for v in t_ids], dtype=int)
        if len(gi) and len(ti):
            dist = np.linalg.norm(g_xy[:, None, :] - t_xy[None, :, :], axis=2)
            sim = np.clip(1.0 - dist / ZERO_DISTANCE_M, 0.0, 1.0)
        else:
            sim = np.zeros((len(gi), len(ti)))
        steps.append((gi, ti, sim))

    # Global alignment between every ground-truth id and every predicted id.
    potential = np.zeros((len(gt_ids), len(tr_ids)))
    gt_count = np.zeros((len(gt_ids), 1))
    tr_count = np.zeros((1, len(tr_ids)))
    for gi, ti, sim in steps:
        if len(gi) and len(ti):
            denom = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
            sim_iou = np.where(denom > EPS, sim / np.maximum(denom, EPS), 0.0)
            potential[gi[:, None], ti[None, :]] += sim_iou
        gt_count[gi, 0] += 1
        tr_count[0, ti] += 1
    alignment = potential / np.maximum(gt_count + tr_count - potential, EPS)

    tp = np.zeros(len(ALPHAS))
    fn = np.zeros(len(ALPHAS))
    fp = np.zeros(len(ALPHAS))
    loc = np.zeros(len(ALPHAS))
    matches = np.zeros((len(ALPHAS), len(gt_ids), len(tr_ids)))
    for gi, ti, sim in steps:
        if not len(gi) or not len(ti):
            fn += len(gi)
            fp += len(ti)
            continue
        score = alignment[gi[:, None], ti[None, :]] * sim
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = sim[rows, cols] >= alpha - EPS
            r, c = rows[ok], cols[ok]
            n = len(r)
            tp[a] += n
            fn[a] += len(gi) - n
            fp[a] += len(ti) - n
            if n:
                loc[a] += sim[r, c].sum()
                matches[a, gi[r], ti[c]] += 1

    assa = np.zeros(len(ALPHAS))
    for a in range(len(ALPHAS)):
        m = matches[a]
        ass_iou = m / np.maximum(gt_count + tr_count - m, 1)
        assa[a] = (m * ass_iou).sum() / max(1.0, tp[a])
    deta = tp / np.maximum(1.0, tp + fn + fp)
    loca = np.maximum(1e-10, loc) / np.maximum(1e-10, tp)
    h = np.sqrt(deta * assa)
    return Score(float(h.mean()), float(deta.mean()), float(assa.mean()), float(loca.mean()),
                 len(gt_ids), len(tr_ids), len(all_frames))
