"""Tests for src/stats_tests.py."""

import pytest

from src.stats_tests import chi_square_test, mann_whitney_test, show_test


def test_chi_square_finds_a_strong_link():
    result = chi_square_test([[90, 10], [10, 90]])
    assert result["dof"] == 1
    assert result["p"] < 0.001
    assert result["effect"] == pytest.approx(0.8)
    assert result["min_expected"] == 50


def test_chi_square_sees_no_link_when_rates_are_equal():
    result = chi_square_test([[50, 50], [50, 50]])
    assert result["statistic"] == 0
    assert result["effect"] == 0
    assert result["p"] == pytest.approx(1.0)


def test_chi_square_dof_for_bigger_table():
    result = chi_square_test([[10, 20], [12, 18], [11, 19], [9, 21]])
    assert result["dof"] == 3


def test_mann_whitney_direction_and_effect_size():
    small = [1, 2, 3, 4, 5, 6, 7, 8]
    large = [5, 6, 7, 8, 9, 10, 11, 12]
    result = mann_whitney_test(large, small, alternative="greater")
    assert result["p"] < 0.05
    assert result["cles"] > 0.5
    assert result["effect"] == pytest.approx(2 * result["cles"] - 1)
    # the other direction must not be significant
    assert mann_whitney_test(small, large, alternative="greater")["p"] > 0.9


def test_mann_whitney_same_values_gives_no_effect():
    values = [1, 2, 3, 4, 5, 6]
    result = mann_whitney_test(values, values)
    assert result["cles"] == pytest.approx(0.5)
    assert result["effect"] == pytest.approx(0)


def test_show_test_prints_all_parts(capsys):
    result = chi_square_test([[90, 10], [10, 90]])
    show_test("T1: demo", "no link", result, ["extra line"], "it matters", n_tests=5)
    text = capsys.readouterr().out
    for part in ["T1: demo", "no link", "chi-square", "Degrees of freedom: 1", "p-value",
                 "Cramer's V", "Smallest expected count", "extra line", "reject H0", "Bonferroni", "it matters"]:  # fmt: skip
        assert part in text
