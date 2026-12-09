"""Sixth feature group built on ``error_code``: does it add anything?

The five declared groups gave no lift for the tree model, so this pass tries features derived
from the column that carries most of the signal: anomaly rate and frequency per error code
(out of fold), session duration minus the median of the same error code, per-account error
diversity and error rate (no labels), and "error code and 3+ retries".

Rule fixed before running: the group enters the tuned model only if its PR-AUC delta interval
excludes 0 for LightGBM. Trains on the training split only and writes
``reports/ablation_error_signal.csv`` and ``reports/figures/ablation_error_signal.png``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from src.pipeline import load_splits, split_xy
from src.tuning import fixed_lightgbm, fixed_logreg, fold_scores, paired_delta

MODELS = (("LightGBM", fixed_lightgbm), ("LogisticRegression", fixed_logreg))
SETUPS = (
    ("raw + error_signal", ("error_signal",), "raw"),
    ("raw + binned + error_signal", ("binned", "error_signal"), "raw + binned"),
)


def main() -> None:
    train, _, _ = load_splits()
    features, y = split_xy(train)  # noqa: N806 (matches the pipeline API)
    n_test = len(y) // 5
    n_train = len(y) - n_test
    rows = []
    for model_name, make_estimator in MODELS:
        raw = fold_scores(make_estimator, features, y, (), ())
        binned = fold_scores(make_estimator, features, y, ("binned",), ())
        reference = {"raw": raw, "raw + binned": binned}
        for setup_name, groups, base_name in SETUPS:
            scores = fold_scores(make_estimator, features, y, groups, ())
            row = {
                "model": model_name,
                "setup": setup_name,
                "vs": base_name,
                "pr_auc": scores["pr_auc"].mean(),
                "roc_auc": scores["roc_auc"].mean(),
            }
            for metric in ("pr_auc", "roc_auc"):
                delta = paired_delta(scores, reference[base_name], metric, n_train, n_test)
                row[f"{metric}_delta"] = delta["delta"]
                row[f"{metric}_ci_low"] = delta["ci_low"]
                row[f"{metric}_ci_high"] = delta["ci_high"]
                row[f"{metric}_p_value"] = delta["p_value"]
            rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv("reports/ablation_error_signal.csv", index=False)
    print(table.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, metric in zip(axes, ("pr_auc", "roc_auc"), strict=True):
        for model_index, (model_name, _) in enumerate(MODELS):
            part = table[table["model"] == model_name]
            offsets = [(model_index - (len(MODELS) - 1) / 2) * 0.34 for _ in range(len(part))]
            ax.barh(
                [j + o for j, o in enumerate(offsets)],
                part[f"{metric}_delta"],
                xerr=[part[f"{metric}_delta"] - part[f"{metric}_ci_low"],
                      part[f"{metric}_ci_high"] - part[f"{metric}_delta"]],
                height=0.3,
                label=model_name,
                capsize=3,
            )
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(range(len(SETUPS)))
        ax.set_yticklabels([f"{name}\nvs {base}" for name, _, base in SETUPS], fontsize=8)
        ax.set_title(f"{metric.replace('_', '-').upper()} delta, 95% CI (3x5 CV)")
        ax.grid(axis="x", alpha=0.3)
        ax.margins(x=0.12)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%+.3f"))
    axes[0].legend(fontsize=8)
    fig.suptitle("Sixth group (error_code features): delta against the base setup", fontsize=10)
    fig.tight_layout()
    fig.savefig("reports/figures/ablation_error_signal.png", dpi=150)
    print("wrote reports/ablation_error_signal.csv and reports/figures/ablation_error_signal.png")


if __name__ == "__main__":
    main()
