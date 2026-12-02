"""The Hungarian solver against brute force, and gated matching."""

import itertools

import numpy as np
import pytest

from tracking_zones.assignment import linear_sum_assignment, match


def brute(cost):
    n, m = cost.shape
    if n <= m:
        return min(sum(cost[i, p[i]] for i in range(n)) for p in itertools.permutations(range(m), n))
    return brute(cost.T)


@pytest.mark.parametrize("shape", [(1, 1), (3, 3), (2, 5), (5, 2), (4, 6), (6, 6)])
def test_matches_brute_force(shape):
    rng = np.random.default_rng(sum(shape))
    for _ in range(20):
        cost = rng.uniform(0, 10, shape).round(1)
        rows, cols = linear_sum_assignment(cost)
        assert len(rows) == min(shape) and len(set(rows)) == len(rows) and len(set(cols)) == len(cols)
        assert cost[rows, cols].sum() == pytest.approx(brute(cost))


def test_empty_matrix():
    rows, cols = linear_sum_assignment(np.zeros((0, 3)))
    assert len(rows) == 0 and len(cols) == 0


def test_gate_drops_far_pairs_without_crowding_out_near_ones():
    # Row 0 is near column 1 only; a plain assignment would hand it column 0 to save row 1.
    cost = np.array([[5.0, 0.4], [0.3, 0.35]])
    pairs, rows, cols = match(cost, threshold=1.0)
    assert sorted(pairs) == [(0, 1), (1, 0)]
    pairs, rows, cols = match(np.array([[2.0, 3.0]]), threshold=1.0)
    assert pairs == [] and rows == [0] and cols == [0, 1]
