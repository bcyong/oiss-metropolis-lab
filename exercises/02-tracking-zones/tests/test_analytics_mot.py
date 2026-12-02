"""CLEAR MOT and IDF1 on floor positions."""

import numpy as np
import pytest

from tracking_zones.mot import score

F = 20


def lanes(n=2):
    xy = np.zeros((n, F, 2))
    for i in range(n):
        xy[i, :, 0] = np.linspace(0, 4, F)
        xy[i, :, 1] = 2.0 * i
    return xy


def test_perfect_tracking():
    t = lanes()
    s = score(t, np.ones((2, F), bool), t + 0.1, np.ones((2, F), bool))
    assert s["MOTA"] == 1.0 and s["IDF1"] == 1.0 and s["idSwitches"] == 0
    assert s["MOTP"] == pytest.approx(np.hypot(0.1, 0.1), abs=1e-3)


def test_swapped_ids_cost_a_switch_and_idf1():
    t = lanes()
    lab = t.copy()
    lab[0, 10:], lab[1, 10:] = t[1, 10:], t[0, 10:]  # the two lab tracks trade shoppers halfway
    s = score(t, np.ones((2, F), bool), lab, np.ones((2, F), bool))
    assert s["idSwitches"] == 2
    assert s["MOTA"] == pytest.approx(1 - 2 / 40)
    assert s["IDF1"] == pytest.approx(0.5)


def test_misses_and_false_positives():
    t = lanes(1)
    lab = np.concatenate([t, t + [0, 5]])  # one right, one ghost 5 m away
    present = np.ones((2, F), bool)
    present[0, :5] = False  # and the right one starts late
    s = score(t, np.ones((1, F), bool), lab, present)
    assert s["misses"] == 5 and s["falsePositives"] == F
    assert s["MOTA"] == pytest.approx(1 - (5 + F) / F)
