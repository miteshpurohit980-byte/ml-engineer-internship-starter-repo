"""Make the 8 EDA figures for Task 1.3 and save them in reports/figures/.

Run from the repository root:
    python src/plots.py

Every figure uses the TRAIN split only. Exploring val or test rows would let what we see
there influence our modelling choices, which is a quiet form of data leakage.
"""

import os
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

# Lets "python src/plots.py" find the src package when run from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_data  # noqa: E402

BLUE = "#4C72B0"
RED = "#C44E52"


def save_figure(fig, caption, name, out_dir):
    """Add the one-sentence takeaway under the plot, save the PNG (dpi 150) and return its path."""
    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.text(0.5, 0.02, textwrap.fill(caption, width=110), ha="center", va="bottom", fontsize=10)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def rate_by(train_df, column):
    """Anomaly rate in percent, and row count, for each value of a column."""
    groups = train_df.groupby(column, observed=True)["is_anomaly"]
    return pd.DataFrame({"rate": groups.mean() * 100, "rows": groups.size()})


def plot_distributions(train_df, out_dir):
    """Figure 1: histograms of the three numeric measurements."""
    columns = [
        ("latency_ms", "Latency (ms)"),
        ("payload_size_kb", "Payload size (KB)"),
        ("session_duration_sec", "Session duration (seconds)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    skews = {}
    for ax, (col, label) in zip(axes, columns, strict=True):
        values = train_df[col]
        skews[col] = values.skew()
        if skews[col] > 1:
            # a strongly right-skewed column is easier to read on a log scale
            bins = np.logspace(np.log10(values.min()), np.log10(values.max()), 40)
            ax.set_xscale("log")
            label = label + ", log scale"
        else:
            bins = 40
        ax.hist(values, bins=bins, color=BLUE)
        ax.axvline(values.median(), color=RED, linestyle="--", label=f"median = {values.median():.1f}")
        ax.set_title(f"{col} (skew {skews[col]:.2f})")
        ax.set_xlabel(label)
        ax.set_ylabel("Number of rows")
        ax.legend()
    fig.suptitle("Figure 1: Distribution of latency, payload size and session duration (train split)", fontsize=13)
    caption = (
        f"Payload size and session duration are still right-skewed (skew {skews['payload_size_kb']:.2f} and "
        f"{skews['session_duration_sec']:.2f}, drawn on log scales), and the tall bars at the cap limits and at "
        f"the {train_df['session_duration_sec'].median():.1f} s median are capped or filled-in values, not real behavior."
    )
    return save_figure(fig, caption, "fig1_distributions.png", out_dir)


def plot_target_balance(train_df, out_dir):
    """Figure 2: how many rows are normal and how many are anomalies."""
    counts = train_df["is_anomaly"].value_counts().sort_index()
    percents = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(["Normal (0)", "Anomaly (1)"], counts.values, color=[BLUE, RED])
    for bar, count, percent in zip(bars, counts.values, percents.values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, count, f"{count:,}\n({percent:.2f}%)", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_title("Figure 2: Target balance of is_anomaly (train split)")
    ax.set_xlabel("Class of is_anomaly")
    ax.set_ylabel("Number of rows")
    ax.legend(bars, ["Normal rows", "Anomaly rows"])
    ratio = counts[0] / counts[1]
    caption = (
        f"Only {counts[1]:,} of {counts.sum():,} training rows ({percents[1]:.2f}%) are anomalies, "
        f"so the classes are imbalanced about {ratio:.0f} to 1 and plain accuracy would be misleading."
    )
    return save_figure(fig, caption, "fig2_target_balance.png", out_dir)


def plot_correlation(train_df, out_dir):
    """Figure 3: correlation heatmap of the numeric columns."""
    columns = ["session_duration_sec", "payload_size_kb", "latency_ms", "retry_count", "is_anomaly"]
    corr = train_df[columns].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax,
                cbar_kws={"label": "Pearson correlation (no unit)"})  # fmt: skip
    ax.set_title("Figure 3: Correlation of the numeric columns (train split)")
    ax.set_xlabel("Column")
    ax.set_ylabel("Column")
    ax.tick_params(axis="x", rotation=30)
    with_target = corr["is_anomaly"].drop("is_anomaly")
    best = with_target.abs().idxmax()
    features = corr.drop(index="is_anomaly", columns="is_anomaly")
    between = features.where(~np.eye(len(features), dtype=bool)).abs().max().max()
    caption = (
        f"Every numeric column has only a weak straight-line link to is_anomaly (the largest is {best} with "
        f"r={with_target[best]:.2f}), and the features are barely correlated with each other "
        f"(largest |r|={between:.2f}), so there is no collinearity to worry about."
    )
    return save_figure(fig, caption, "fig3_correlation_heatmap.png", out_dir)


def plot_error_code(train_df, out_dir):
    """Figure 4: anomaly rate for each error_code."""
    table = rate_by(train_df, "error_code").sort_values("rate")
    overall = train_df["is_anomaly"].mean() * 100
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(table.index.astype(str), table["rate"], color=BLUE)
    label_x = table["rate"].max() * 1.03  # one column of labels, so the dashed line never crosses them
    for position, (rate, rows) in enumerate(zip(table["rate"], table["rows"], strict=True)):
        ax.text(label_x, position, f"{rate:.1f}%  (n = {rows:,})", va="center")
    ax.axvline(overall, color=RED, linestyle="--", label=f"overall rate = {overall:.1f}%")
    ax.set_xlim(0, table["rate"].max() * 1.4)
    ax.set_title("Figure 4: Anomaly rate by error_code (train split)")
    ax.set_xlabel("Anomaly rate (% of rows)")
    ax.set_ylabel("error_code (NONE = no error)")
    ax.legend(loc="lower center")
    with_error = train_df[train_df["error_code"] != "NONE"]["is_anomaly"].mean() * 100
    no_error = table.loc["NONE", "rate"]
    caption = (
        f"Rows with an error code are anomalies {with_error:.1f}% of the time versus {no_error:.1f}% "
        f"for rows with no error, about {with_error / no_error:.0f} times higher."
    )
    return save_figure(fig, caption, "fig4_error_code_vs_anomaly.png", out_dir)


def plot_retry_count(train_df, out_dir):
    """Figure 5: anomaly rate for each retry_count."""
    table = rate_by(train_df, "retry_count")
    overall = train_df["is_anomaly"].mean() * 100
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels = [f"{count}\n(n = {rows:,})" for count, rows in zip(table.index, table["rows"], strict=True)]
    ax.bar(labels, table["rate"], color=BLUE)
    for position, rate in enumerate(table["rate"]):
        ax.text(position, max(rate, overall) + 1, f"{rate:.1f}%", ha="center")
    ax.axhline(overall, color=RED, linestyle="--", label=f"overall rate = {overall:.1f}%")
    ax.set_ylim(0, table["rate"].max() * 1.3)
    ax.set_title("Figure 5: Anomaly rate by retry_count (train split)")
    ax.set_xlabel("retry_count (number of retries)")
    ax.set_ylabel("Anomaly rate (% of rows)")
    ax.legend(loc="upper left")
    low = train_df[train_df["retry_count"] <= 2]["is_anomaly"].mean() * 100
    high = train_df[train_df["retry_count"] >= 4]
    caption = (
        f"The anomaly rate is {low:.1f}% for 0 to 2 retries but {table.loc[3, 'rate']:.1f}% at 3 retries "
        f"and {high['is_anomaly'].mean() * 100:.1f}% for 4 to 7 retries (only {len(high)} rows), "
        f"so the jump at 3 retries matters more than a straight line."
    )
    return save_figure(fig, caption, "fig5_retry_count_vs_anomaly.png", out_dir)


def plot_payload_by_class(train_df, out_dir):
    """Figure 6: payload size for normal rows and for anomaly rows."""
    normal = train_df[train_df["is_anomaly"] == 0]
    anomaly = train_df[train_df["is_anomaly"] == 1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.boxplot([normal["payload_size_kb"], anomaly["payload_size_kb"]], showmeans=True)
    ax.set_yscale("log")
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"Normal (n = {len(normal):,})", f"Anomaly (n = {len(anomaly):,})"])
    ax.set_title("Figure 6: Payload size for normal and anomaly rows (train split)")
    ax.set_xlabel("Class of is_anomaly")
    ax.set_ylabel("Payload size (KB), log scale")
    legend_items = [
        Line2D([0], [0], color="orange", label="median"),
        Line2D([0], [0], color="green", marker="^", linestyle="", label="mean"),
    ]
    ax.legend(handles=legend_items, loc="upper left")
    capped_normal = normal["payload_size_kb_was_capped"].mean() * 100
    capped_anomaly = anomaly["payload_size_kb_was_capped"].mean() * 100
    caption = (
        f"Anomaly rows have a larger typical payload (median {anomaly['payload_size_kb'].median():.1f} KB "
        f"versus {normal['payload_size_kb'].median():.1f} KB), and {capped_anomaly:.0f}% of them hit the "
        f"payload cap versus {capped_normal:.1f}% of normal rows."
    )
    return save_figure(fig, caption, "fig6_payload_by_anomaly.png", out_dir)


def plot_latency_by_tier(train_df, out_dir):
    """Figure 7: latency boxplots for each client tier."""
    tiers = ["Starter", "Pro", "Enterprise", "VIP", "UNKNOWN"]
    data = [train_df[train_df["client_tier"] == tier]["latency_ms"] for tier in tiers]
    labels = [f"{tier}\n(n = {len(values):,})" for tier, values in zip(tiers, data, strict=True)]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(tiers) + 1))
    ax.set_xticklabels(labels)
    overall = train_df["latency_ms"].median()
    ax.axhline(overall, color=RED, linestyle="--", label=f"overall median = {overall:.1f} ms")
    ax.set_ylim(0, train_df["latency_ms"].max() * 1.2)  # headroom for the legend
    ax.set_title("Figure 7: Latency by client tier, with outliers (train split)")
    ax.set_xlabel("client_tier")
    ax.set_ylabel("Latency (ms)")
    ax.legend(loc="upper left")
    medians = [values.median() for values in data]
    caption = (
        f"Median latency is almost the same for every client tier ({min(medians):.1f} to {max(medians):.1f} ms), "
        f"and the long upper tail was capped at {train_df['latency_ms'].max():.0f} ms for all of them."
    )
    return save_figure(fig, caption, "fig7_latency_by_tier.png", out_dir)


def plot_retry_error_heatmap(train_df, out_dir):
    """Figure 8: anomaly rate for retry_count group by error present or not."""
    df = train_df.copy()
    df["retries"] = np.where(df["retry_count"] >= 3, "3 or more retries", "0 to 2 retries")
    df["error"] = np.where(df["error_code"] != "NONE", "Error code present", "No error")
    groups = df.groupby(["retries", "error"])["is_anomaly"]
    order = ["No error", "Error code present"]
    rates = (groups.mean() * 100).unstack()[order]
    rows = groups.size().unstack()[order]
    positives = groups.sum().unstack()[order]
    notes = rates.round(1).astype(str) + "%\n" + positives.astype(str) + " of " + rows.map("{:,}".format)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(rates, annot=notes, fmt="", cmap="Reds", ax=ax, annot_kws={"fontsize": 12},
                cbar_kws={"label": "Anomaly rate (% of rows)"})  # fmt: skip
    ax.tick_params(axis="y", rotation=0)
    ax.set_title("Figure 8: Anomaly rate by retries and error code (train split)")
    ax.set_xlabel("error_code")
    ax.set_ylabel("retry_count group")
    both = rates.loc["3 or more retries", "Error code present"]
    neither = rates.loc["0 to 2 retries", "No error"]
    caption = (
        f"Rows with both an error code and 3 or more retries are anomalies {both:.1f}% of the time "
        f"({positives.loc['3 or more retries', 'Error code present']} of "
        f"{rows.loc['3 or more retries', 'Error code present']} rows) versus {neither:.1f}% with neither."
    )
    return save_figure(fig, caption, "fig8_retry_error_heatmap.png", out_dir)


def main(data_path="data/clean/clean.parquet", out_dir="reports/figures"):
    """Make all 8 figures from the train split and return the 8 file paths."""
    df = load_data(data_path)
    train_df = df[df["split"] == "train"]  # train only, so we never peek at val or test
    plot_functions = [
        plot_distributions,
        plot_target_balance,
        plot_correlation,
        plot_error_code,
        plot_retry_count,
        plot_payload_by_class,
        plot_latency_by_tier,
        plot_retry_error_heatmap,
    ]
    paths = []
    for plot_function in plot_functions:
        path = plot_function(train_df, out_dir)
        print("Saved", path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    main()
