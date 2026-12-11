"""Tests for src/threshold_sweep.py."""

import numpy as np
import pytest

from src.threshold_sweep import sweep

Y = np.array([1, 1, 0, 0, 0, 1])
PROB = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.3])


def test_sweep_counts_at_each_threshold():
    table = sweep(Y, PROB, [0.25, 0.75, 0.95]).set_index("threshold")
    low = table.loc[0.25]  # flags 0.9, 0.8, 0.7, 0.3: three catches out of four flagged
    assert low["flagged"] == 4
    assert low["precision"] == pytest.approx(0.75)
    assert low["recall"] == pytest.approx(1.0)
    assert low["reviews_per_catch"] == pytest.approx(4 / 3)
    high = table.loc[0.75]
    assert (high["flagged"], high["precision"]) == (2, 1.0)
    assert high["recall"] == pytest.approx(2 / 3)


def test_sweep_handles_a_threshold_that_flags_nothing_and_sorts():
    table = sweep(Y, PROB, [0.95, 0.25])
    assert list(table["threshold"]) == [0.25, 0.95]
    empty = table.iloc[1]
    assert empty["flagged"] == 0
    assert empty["f1"] == 0.0
    assert np.isnan(empty["precision"])
    assert np.isnan(empty["reviews_per_catch"])
