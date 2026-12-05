"""Small helpers for the hypothesis tests in the EDA notebook (plain scipy)."""

import numpy as np
from scipy import stats


def chi_square_test(table) -> dict:
    """Chi-square test of independence for a table of counts.

    Rows are groups and columns are classes. The effect size is Cramer's V
    (0 means no link, 1 means a perfect link). No Yates correction is used,
    because we only call this when all expected counts are large.

    Args:
        table: Counts as a DataFrame or a 2D list or array.

    Returns:
        A dict with statistic, dof, p, effect, min_expected and the test names.

    Examples:
        >>> result = chi_square_test([[30, 10], [10, 30]])
        >>> result["dof"], round(result["statistic"], 1), round(result["effect"], 2)
        (1, 20.0, 0.5)
    """
    counts = np.asarray(table)
    chi2, p, dof, expected = stats.chi2_contingency(counts, correction=False)
    smaller_side = min(counts.shape) - 1
    cramers_v = np.sqrt(chi2 / (counts.sum() * smaller_side))
    return {
        "test_name": "chi-square test of independence",
        "statistic_name": "chi-square",
        "statistic": float(chi2),
        "dof": int(dof),
        "p": float(p),
        "effect_name": "Cramer's V",
        "effect": float(cramers_v),
        "min_expected": float(expected.min()),
    }


def mann_whitney_test(group_a, group_b, alternative: str = "two-sided") -> dict:
    """Mann-Whitney U test: do values in group_a tend to be larger or smaller than in group_b?

    It compares ranks, so skew and outliers do not matter. The effect sizes are the
    common language effect size (cles: the chance that a random value from group_a is
    larger than one from group_b, 0.5 means no difference) and the rank-biserial
    correlation (2 * cles - 1, from -1 to 1, 0 means no difference).

    Args:
        group_a: First group of numbers.
        group_b: Second group of numbers.
        alternative: "two-sided", "greater" (a larger than b) or "less".

    Returns:
        A dict with statistic, dof (None, a rank test has none), p, effect, cles.

    Examples:
        >>> result = mann_whitney_test([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
        >>> result["statistic"], result["cles"], result["effect"]
        (0.0, 0.0, -1.0)
    """
    result = stats.mannwhitneyu(group_a, group_b, alternative=alternative)
    cles = result.statistic / (len(group_a) * len(group_b))
    return {
        "test_name": f"Mann-Whitney U test ({alternative})",
        "statistic_name": "Mann-Whitney U",
        "statistic": float(result.statistic),
        "dof": None,
        "p": float(result.pvalue),
        "effect_name": "rank-biserial r",
        "effect": float(2 * cles - 1),
        "cles": float(cles),
        "min_expected": None,
    }


def show_test(title, null, result, extra_lines, meaning, n_tests, alpha=0.05):
    """Print one test result in a clear block: null, statistic, df, p, effect, decision, meaning."""
    bonferroni = alpha / n_tests
    print("=" * 70)
    print(title)
    print("=" * 70)
    print("Null hypothesis (H0):", null)
    print("Test:", result["test_name"])
    print(f"Statistic: {result['statistic_name']} = {result['statistic']:.2f}")
    if result["dof"] is None:
        print("Degrees of freedom: none (rank-based test)")
    else:
        print("Degrees of freedom:", result["dof"])
    print(f"p-value: {result['p']:.3g}")
    print(f"Effect size: {result['effect_name']} = {result['effect']:.3f}")
    if result["min_expected"] is not None:
        print(f"Smallest expected count: {result['min_expected']:.1f} (rule: at least 5)")
    for line in extra_lines:
        print(line)
    decision = "reject H0" if result["p"] < alpha else "do not reject H0"
    print(f"Decision at alpha = {alpha}: {decision}")
    survives = "yes" if result["p"] < bonferroni else "no"
    print(f"Still significant after Bonferroni (alpha = {alpha} / {n_tests} = {bonferroni:.3f})? {survives}")
    print("Meaning:", meaning)
    print()
