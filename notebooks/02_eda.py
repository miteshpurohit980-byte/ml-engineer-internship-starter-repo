# %% [markdown]
# # Task 1.3: Exploratory data analysis and hypothesis tests
#
# Story of this notebook:
# 1. Load the cleaned data and keep the train split only.
# 2. Look at the 8 figures, each with its takeaway.
# 3. Write down the hypotheses (before testing).
# 4. Test them.
# 5. What this means for Week 2.

# %%
import os
import sys

import pandas as pd
from IPython.display import Image

sys.path.insert(0, "..")  # the notebook runs inside notebooks/, so go up one folder to find src/

from src.cleaning import clean_telemetry_pipeline  # noqa: E402
from src.plots import (  # noqa: E402
    plot_correlation,
    plot_distributions,
    plot_error_code,
    plot_latency_by_tier,
    plot_payload_by_class,
    plot_retry_count,
    plot_retry_error_heatmap,
    plot_target_balance,
)
from src.stats_tests import chi_square_test, mann_whitney_test, show_test  # noqa: E402
from src.utils import load_data  # noqa: E402

RAW_PATH = "../data/raw/attenomy_telemetry_raw.csv"
CLEAN_PATH = "../data/clean/clean.parquet"
FIGURE_DIR = "../reports/figures"
N_TESTS = 5  # how many hypotheses we test (used for the Bonferroni note)

# %% [markdown]
# ## 1. Load the cleaned data, train split only
#
# We explore the **train** rows only, so we never peek at val or test (no data leakage).

# %%
if not os.path.exists(CLEAN_PATH):
    clean_telemetry_pipeline(RAW_PATH, CLEAN_PATH)  # make the file if 01_cleaning has not been run yet

df = load_data(CLEAN_PATH)
train_df = df[df["split"] == "train"]
print("All rows:", len(df), "| Train rows used here:", len(train_df))
print("Anomalies in train:", train_df["is_anomaly"].sum())

# %% [markdown]
# ## 2. The 8 figures
#
# The figures come from `src/plots.py`. Each one is saved in `reports/figures/` and shown here.

# %%
Image(filename=plot_distributions(train_df, FIGURE_DIR))

# %% [markdown]
# **Takeaway 1:** Payload size and session duration are still right-skewed (skew 1.14 and 1.08, drawn on log scales),
# and the tall bars at the cap limits and at the 130.1 s median are capped or filled-in values, not real behavior.

# %%
Image(filename=plot_target_balance(train_df, FIGURE_DIR))

# %% [markdown]
# **Takeaway 2:** Only 685 of 17,500 training rows (3.91%) are anomalies, so the classes are imbalanced
# about 25 to 1 and plain accuracy would be misleading.

# %%
Image(filename=plot_correlation(train_df, FIGURE_DIR))

# %% [markdown]
# **Takeaway 3:** Every numeric column has only a weak straight-line link to is_anomaly (the largest is
# retry_count with r=0.10), and the features are barely correlated with each other (largest |r|=0.01),
# so there is no collinearity to worry about.

# %%
Image(filename=plot_error_code(train_df, FIGURE_DIR))

# %% [markdown]
# **Takeaway 4:** Rows with an error code are anomalies 22.3% of the time versus 2.3% for rows with no error,
# about 10 times higher.

# %%
Image(filename=plot_retry_count(train_df, FIGURE_DIR))

# %% [markdown]
# **Takeaway 5:** The anomaly rate is 3.3% for 0 to 2 retries but 19.7% at 3 retries and 15.9% for 4 to 7 retries
# (only 164 rows), so the jump at 3 retries matters more than a straight line.

# %%
Image(filename=plot_payload_by_class(train_df, FIGURE_DIR))

# %% [markdown]
# **Takeaway 6:** Anomaly rows have a larger typical payload (median 21.8 KB versus 16.3 KB), and 25% of them
# hit the payload cap versus 7.5% of normal rows.

# %%
Image(filename=plot_latency_by_tier(train_df, FIGURE_DIR))

# %% [markdown]
# **Takeaway 7:** Median latency is almost the same for every client tier (69.7 to 72.5 ms), and the long upper
# tail was capped at 167 ms for all of them.

# %%
Image(filename=plot_retry_error_heatmap(train_df, FIGURE_DIR))

# %% [markdown]
# **Takeaway 8:** Rows with both an error code and 3 or more retries are anomalies 58.7% of the time
# (44 of 75 rows) versus 1.8% with neither.

# %% [markdown]
# ## 3. Hypotheses (written before testing)
#
# H1 to H3 came from looking at figures 4 to 6, and H4 and H5 are checks where we expect little or nothing.
# Because we looked at the same train rows to pick them, the p-values below are a first check.
# The fair confirmation is to repeat the tests on the validation split in Week 2.
#
# | # | Hypothesis | H0 (null) | H1 (alternative) | Status |
# | :--- | :--- | :--- | :--- | :--- |
# | H1 | Rows with an error code are more often anomalies | Anomaly rate is the same with and without an error code | Rate differs (we expect higher with an error) | Formally tested: chi-square |
# | H2 | Payload size is larger for anomalies | Payload sizes of anomaly and normal rows come from the same distribution | Anomaly payloads tend to be larger | Formally tested: Mann-Whitney U (one-sided) |
# | H3 | The anomaly rate is higher at 3 or more retries | Anomaly rate is the same below and at 3 or more retries | Rate differs (we expect higher at 3 or more) | Formally tested: chi-square |
# | H4 | Latency differs between anomalies and normal rows (we expect a weak difference) | Same latency distribution in both classes | Latency distributions differ | Formally tested: Mann-Whitney U (two-sided) |
# | H5 | The anomaly rate differs across channels (we expect little or no difference) | Anomaly rate is the same in all 4 channels | At least one channel differs | Formally tested: chi-square |
# | H6 | The anomaly rate depends on the hour of the day | Rate is the same in every hour | Rate differs by hour | Described only (see below) |

# %% [markdown]
# ### Assumptions and how skew and outliers are handled
#
# - **Chi-square tests (H1, H3, H5):** they need counts, independent rows and expected counts of at least 5.
#   We print the smallest expected count for each test. Rows are not perfectly independent, because one
#   account appears in many rows (1,501 accounts in 25,000 rows). We accept that and note it as a limit.
# - **Mann-Whitney U tests (H2, H4):** they compare ranks, so skew and outliers do not break them, and no normal
#   distribution is needed. That is why we did not use a t-test: payload and latency are skewed.
#   The capped values make ties (for example 8.2% of payload rows sit exactly at the cap of 75 KB).
#   scipy corrects for ties. We read the result as "values in one group tend to be larger", not as a test of medians.
# - **Effect sizes:** with 17,500 rows even tiny differences get small p-values, so we always report an effect
#   size. Cramer's V: about 0.1 is small, 0.3 medium, 0.5 large. For Mann-Whitney we report the chance that a
#   random anomaly row is larger than a random normal row (0.5 means no difference) and the rank-biserial r.
# - **Multiple testing:** we run 5 tests, so a Bonferroni threshold is 0.05 / 5 = 0.01 for each test.

# %% [markdown]
# ## 4. The tests
#
# ### H1: error code and anomalies

# %%
has_error = train_df["error_code"] != "NONE"
table = pd.crosstab(has_error, train_df["is_anomaly"])  # rows: no error / error, columns: normal / anomaly
result = chi_square_test(table)

rate_error = table.loc[True, 1] / table.loc[True].sum() * 100
rate_no_error = table.loc[False, 1] / table.loc[False].sum() * 100
show_test(
    "H1: error code and anomalies",
    "the anomaly rate is the same with and without an error code",
    result,
    [
        f"Anomaly rate with an error code: {rate_error:.2f}% | without: {rate_no_error:.2f}%",
        f"Rate ratio: {rate_error / rate_no_error:.1f}",
    ],
    f"A row with an error code is about {rate_error / rate_no_error:.0f} times more likely to be an anomaly "
    f"({rate_error:.1f}% versus {rate_no_error:.1f}%), a medium-sized link, so error_code will be a strong "
    "feature. We must still check that it is known when the anomaly decision is made.",
    N_TESTS,
)

# %% [markdown]
# ### H2: payload size is larger for anomalies

# %%
anomaly_df = train_df[train_df["is_anomaly"] == 1]
normal_df = train_df[train_df["is_anomaly"] == 0]
result = mann_whitney_test(anomaly_df["payload_size_kb"], normal_df["payload_size_kb"], alternative="greater")

show_test(
    "H2: payload size and anomalies",
    "anomaly and normal rows have the same payload size distribution",
    result,
    [
        f"Median payload: anomaly {anomaly_df['payload_size_kb'].median():.1f} KB | "
        f"normal {normal_df['payload_size_kb'].median():.1f} KB",
        f"Chance that a random anomaly row has a larger payload than a random normal row: {result['cles']:.3f}",
    ],
    f"Anomaly rows tend to have larger payloads (a random anomaly row beats a random normal row "
    f"{result['cles'] * 100:.1f}% of the time instead of 50%), but the effect is small, "
    "so payload size helps only a little on its own.",
    N_TESTS,
)

# %% [markdown]
# ### H3: 3 or more retries

# %%
many_retries = train_df["retry_count"] >= 3
table = pd.crosstab(many_retries, train_df["is_anomaly"])
result = chi_square_test(table)

rate_many = table.loc[True, 1] / table.loc[True].sum() * 100
rate_few = table.loc[False, 1] / table.loc[False].sum() * 100
show_test(
    "H3: 3 or more retries and anomalies",
    "the anomaly rate is the same below 3 retries and at 3 or more",
    result,
    [
        f"Anomaly rate with 3 or more retries: {rate_many:.2f}% | with 0 to 2: {rate_few:.2f}%",
        f"Rate ratio: {rate_many / rate_few:.1f}",
    ],
    f"Rows with 3 or more retries are anomalies {rate_many:.1f}% of the time versus {rate_few:.1f}%, "
    f"about {rate_many / rate_few:.1f} times higher, a small to medium link, "
    "so retry_count works best as a threshold feature (3 or more) and not as a straight line.",
    N_TESTS,
)

# %% [markdown]
# ### H4: latency and anomalies (we expect a weak difference)

# %%
result = mann_whitney_test(anomaly_df["latency_ms"], normal_df["latency_ms"])

show_test(
    "H4: latency and anomalies",
    "anomaly and normal rows have the same latency distribution",
    result,
    [
        f"Median latency: anomaly {anomaly_df['latency_ms'].median():.1f} ms | "
        f"normal {normal_df['latency_ms'].median():.1f} ms",
        f"Chance that a random anomaly row has a larger latency than a random normal row: {result['cles']:.3f}",
    ],
    "The difference is real but tiny (the chance is 53%, not 50%). With 17,500 rows even a tiny effect is "
    "significant, so latency is not useful on its own for finding anomalies.",
    N_TESTS,
)

# %% [markdown]
# ### H5: channel and anomalies (we expect little or no difference)

# %%
table = pd.crosstab(train_df["channel"], train_df["is_anomaly"])
result = chi_square_test(table)

rates = table[1] / table.sum(axis=1) * 100
show_test(
    "H5: channel and anomalies",
    "the anomaly rate is the same in all 4 channels",
    result,
    ["Anomaly rate per channel: " + ", ".join(f"{name} {rate:.2f}%" for name, rate in rates.items())],
    "We cannot reject H0. The channels have similar anomaly rates and the effect is negligible, "
    "so channel will carry very little signal.",
    N_TESTS,
)

# %% [markdown]
# ### H6: hour of the day (described only, not tested)
#
# Each hour has only about 700 rows and about 28 anomalies, so the hourly rates are noisy.
# We look at the numbers but do not run a formal test.

# %%
by_hour = train_df.groupby(train_df["timestamp"].dt.hour)["is_anomaly"].agg(["mean", "size"])
print(f"Anomaly rate by hour: lowest {by_hour['mean'].min() * 100:.1f}% (hour {by_hour['mean'].idxmin()}), "
      f"highest {by_hour['mean'].max() * 100:.1f}% (hour {by_hour['mean'].idxmax()})")  # fmt: skip
print(f"Rows per hour: {by_hour['size'].min()} to {by_hour['size'].max()}")
print(f"Overall rate: {train_df['is_anomaly'].mean() * 100:.1f}%")

# %% [markdown]
# The hourly rates move between 2.6% and 5.6% around the overall 3.9%. With about 700 rows per hour,
# chance alone moves a rate by roughly 1.5 points either way, and the 24 hours show no clear daily pattern
# (hours 0 and 9 are just the extremes). So H6 has no real support. We keep it as a described, untested idea.

# %% [markdown]
# ## 5. What this means for Week 2
#
# - **Imbalance:** only 3.9% of rows are anomalies (about 25 to 1). Use PR-AUC, recall and F1,
#   stratified cross-validation, and do not trust plain accuracy.
# - **Strongest signals:** `error_code` (H1, effect V=0.29) and `retry_count` at 3 or more (H3, V=0.16).
#   Together they reach 58.7% anomalies (figure 8). Payload size adds a little (H2), and the payload
#   capped flag is worth keeping. Latency, channel and the hour of the day add almost nothing.
# - **Label leakage question:** 47% of anomalies have an error code. Ask the mentor if `error_code` is known
#   at the moment the anomaly decision is made. If the anomaly label is partly built from errors,
#   using it would be leakage. A simple check is to compare a model with and without it.
# - **No collinearity:** the numeric features are almost uncorrelated (largest |r| is 0.01),
#   so there is no need to drop features for that reason.
# - **Next step:** repeat the main tests on the validation split, and fit all encoders and scalers on train only.
