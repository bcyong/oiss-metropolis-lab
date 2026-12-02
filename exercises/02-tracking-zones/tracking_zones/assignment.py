"""Linear assignment (the Hungarian algorithm) for matching tracks to detections.

DeepStream's trackers and the Multi-Camera Tracking microservice both solve this problem
every frame: given a cost for each (track, detection) pair, pick the pairs that minimize
the total cost, each track and each detection used at most once. This is the classic
O(n^3) shortest-augmenting-path form with row and column potentials, written out in numpy
so the lab needs no scipy. It returns the same thing as scipy's linear_sum_assignment.
"""

from __future__ import annotations

import numpy as np


def linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns of a minimum-cost assignment of a rectangular cost matrix.

    Every row is assigned when there are no more rows than columns, and every column
    otherwise. Costs must be finite.
    """
    cost = np.asarray(cost, float)
    if cost.ndim != 2:
        raise ValueError("cost must be a 2-D matrix")
    if cost.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    if not np.isfinite(cost).all():
        raise ValueError("costs must be finite; use a large number for pairs that must not match")
    transposed = cost.shape[0] > cost.shape[1]
    a = cost.T if transposed else cost
    n, m = a.shape

    # 1-indexed potentials u (rows) and v (columns); p[j] is the row assigned to column j.
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, int)
    way = np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = a[i0 - 1] - u[i0] - v[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    cols = np.nonzero(p[1:])[0]
    rows = p[1:][cols] - 1
    order = np.argsort(rows)
    rows, cols = rows[order], cols[order]
    if transposed:
        rows, cols = cols, rows
        order = np.argsort(rows)
        rows, cols = rows[order], cols[order]
    return rows.astype(int), cols.astype(int)


def match(cost: np.ndarray, threshold: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Assign at minimum cost, then drop pairs that cost more than threshold.

    Returns (matched (row, col) pairs, unmatched rows, unmatched columns). Pairs over the
    threshold are priced out before solving, so they can't crowd out an allowed pair.
    """
    cost = np.asarray(cost, float)
    n, m = cost.shape if cost.ndim == 2 else (0, 0)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    big = threshold + 1e6
    priced = np.where(np.isfinite(cost) & (cost <= threshold), cost, big)
    rows, cols = linear_sum_assignment(priced)
    pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if priced[r, c] <= threshold]
    used_r = {r for r, _ in pairs}
    used_c = {c for _, c in pairs}
    return pairs, [r for r in range(n) if r not in used_r], [c for c in range(m) if c not in used_c]
