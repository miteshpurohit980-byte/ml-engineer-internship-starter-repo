"""Tests for src/fairness_plots.py."""

import os

import pytest

from src.fairness_plots import main, wilson_interval


def test_wilson_interval_known_values():
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3)
    assert high == pytest.approx(0.7634, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_main_writes_the_figure(tmp_path):
    out_path = str(tmp_path / "fairness.png")
    main(out_path=out_path)
    assert os.path.getsize(out_path) > 10_000
