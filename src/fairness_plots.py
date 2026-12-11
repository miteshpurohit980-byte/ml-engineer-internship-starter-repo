"""Draw recall and false-positive rate per subgroup from reports/subgroup_metrics.csv."""

import json
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ATTRIBUTES = ["client_tier", "region", "channel", "interaction_type"]


def wilson_interval(successes, n, z=1.96):
    """Wilson 95% interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)  # float error can leave the 0 to 1 range


def main(csv_path="reports/subgroup_metrics.csv", out_path="reports/figures/subgroup_fairness.png"):
    table = pd.read_csv(csv_path)
    with open("models/best_model_meta.json") as file:
        threshold = json.load(file)["thresholds"]["max_f1"]

    rows = [len(table[table["attribute"] == a]) for a in ATTRIBUTES]
    fig, axes = plt.subplots(4, 1, figsize=(7, 9.5), sharex=True, gridspec_kw={"height_ratios": rows})
    for ax, attribute in zip(axes, ATTRIBUTES, strict=True):
        part = table[table["attribute"] == attribute].reset_index(drop=True)
        y = np.arange(len(part))[::-1]
        # recall with its Wilson interval, built from the anomaly count and the recall
        hits = (part["recall"] * part["positives"]).round()
        bounds = [wilson_interval(h, n) for h, n in zip(hits, part["positives"], strict=True)]
        low = part["recall"] - [b[0] for b in bounds]
        high = [b[1] for b in bounds] - part["recall"]
        ax.errorbar(part["recall"], y, xerr=[low, high], fmt="o", color="#1f77b4", capsize=3, label="recall (Wilson 95%)")
        ax.plot(part["false_positive_rate"], y, "D", color="#d62728", markerfacecolor="none", label="false-positive rate")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{g} ({p})" for g, p in zip(part["group"], part["positives"], strict=True)], fontsize=9)
        ax.set_title(attribute, loc="left", fontsize=10)
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("rate")

    caption = (
        f"Test split, threshold {threshold:.3f}. The number in brackets is the group's anomaly count. "
        f"The Wilson intervals are not adjusted for the {len(table)} groups compared."
    )
    fig.suptitle("Recall and false-positive rate by subgroup", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.text(0.5, 0.01, textwrap.fill(caption, 90), ha="center", va="bottom", fontsize=9)
    fig.savefig(out_path, dpi=150)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
