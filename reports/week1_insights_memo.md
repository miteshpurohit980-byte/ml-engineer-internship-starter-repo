# Week 1 Insights Memo: Finding Anomalies in Attenomy Telemetry

Dataset: 25,000 platform interactions, 17 columns after cleaning, split into train 17,500, validation 3,750 and test 3,750 (70/15/15). The target `is_anomaly` is 1 when an interaction was flagged as an operational risk or suspicious. All exploration and tests below use the train split only.

## 1. Headline findings

- **Anomalies are rare.** 685 of 17,500 train rows (3.9%) are anomalies, about 25 normal rows for each one. A model that always says "normal" would be 96% accurate and useless.
- **Error codes are the strongest warning sign.** 22.3% of rows with an error code are anomalies versus 2.3% of rows without one, about 10 times higher.
- **Retries matter after a threshold.** The anomaly rate is 3.3% for 0 to 2 retries but 19.7% at 3 retries. With both an error code and 3 or more retries it reaches 58.7% (44 of 75 rows), versus 1.8% with neither.
- **Most other columns say little.** Anomalies have a somewhat larger payload (median 21.8 KB versus 16.3 KB). Latency, session duration and channel add almost nothing. About 4 in 10 anomalies (271 of 685) show neither signal, so errors and retries alone will not be enough. The numeric columns are barely correlated (largest |r| is 0.01), so collinearity is not a concern.

## 2. Data quality and what we did

- **Clean keys.** No duplicate rows, no repeated or malformed `transaction_id`, and all timestamps are valid (September 2026). No row was dropped.
- **Missing values.** `session_duration_sec` had 972 missing values and 60 impossible negative values (down to -44.2). All 1,032 were filled with the train median, 130.10 seconds (the middle value). 809 blank `client_tier` values became `UNKNOWN`. A blank `error_code` (22,954 rows) means "no error", so it became `NONE`.
- **Inconsistent spelling.** `channel` had 7 spellings of 4 channels (for example `WEB_APP` and `web_app`). 2,472 values were fixed.
- **Extreme values were capped, not deleted.** Values beyond the usual range (1.5 times the middle-50% spread, learned from train only) were cut back: latency 445 values (max 4,706.1 ms to 167.05), payload 2,076 (917.07 KB to 75.0), session duration 1,004 (833.4 s to 535.9). Flags `*_was_capped` record this. The flag `payload_size_kb_was_capped` is informative: 25% of anomalies hit the payload cap versus 7.5% of normal rows.
- **Side effect.** Filling gaps with one median creates a spike at 130.1 seconds in the session duration histogram.
- **No leakage.** The data was split first. Medians and limits come from the train split only.

## 3. Key figures

![Figure 4: Anomaly rate by error code. Rows with any error code are about 10 times more likely to be anomalies (22.3% versus 2.3%).](figures/fig4_error_code_vs_anomaly.png)

![Figure 8: Anomaly rate by retries and error code. With both an error code and 3 or more retries, 58.7% of rows (44 of 75) are anomalies, versus 1.8% with neither.](figures/fig8_retry_error_heatmap.png)

## 4. Hypothesis tests (train split)

| Hypothesis | Test | Statistic | df | p-value | Effect size | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| H1: error code linked to anomalies | chi-square | 1422.5 | 1 | 2.8e-311 | Cramer's V 0.285 (rate ratio 9.9) | Reject H0 |
| H2: payload larger for anomalies | Mann-Whitney U, one-sided | 6,740,357 | none | 1.8e-14 | rank-biserial r 0.170 (chance 0.585) | Reject H0 |
| H3: higher rate at 3 or more retries | chi-square | 441.2 | 1 | 5.8e-98 | Cramer's V 0.159 (rate ratio 5.7) | Reject H0 |
| H4: latency differs | Mann-Whitney U | 6,146,032 | none | 0.0028 | rank-biserial r 0.067 (chance 0.534) | Reject H0, tiny effect |
| H5: rate differs by channel | chi-square | 3.87 | 3 | 0.276 | Cramer's V 0.015 | Do not reject H0 |

How to read it: a chi-square test checks if two things are linked (Cramer's V is the strength, 0 to 1), and Mann-Whitney U checks which group tends to have bigger values ("chance" is the probability that a random anomaly row beats a random normal row, 0.5 means no difference). A small p-value only says the pattern is not luck, and the effect size says how much it matters: error codes and retries are strong, payload is small, and latency is real but tiny (0.534 versus 0.5). We ran 5 tests, so the Bonferroni threshold is 0.05 / 5 = 0.01. H1 to H4 still pass it and H5 does not reject H0.

## 5. Risks and open questions for the mentor

- **Is `error_code` known at prediction time?** 47% of anomalies have an error code. If the anomaly flag is partly built from errors, using it would be leakage (the model would use information it will not have in real life). We will compare models with and without it.
- **Class imbalance (25 to 1).** Accuracy is misleading, so we need other metrics (see next steps).
- **The tests are exploratory.** The hypotheses were chosen after looking at the same train rows, and rows are not fully independent (1,501 accounts repeat across 25,000 rows). The tests must be repeated on the validation split.
- **`client_tier` order is an assumption.** We plan to encode Starter < Pro < Enterprise < VIP, with `UNKNOWN` lowest. Please confirm this order.

## 6. Proposed Week 2 next steps

- **Baseline first.** A simple model (logistic regression) and a tree model, trained on train only. Fit all encoders and scalers on train only.
- **Right metrics.** PR-AUC (how well rare anomalies are ranked; a random model scores about 0.039) and recall at a fixed precision, with F1 as support. Not accuracy.
- **Threshold features.** `has_error` (error code is not `NONE`), `retries_3_or_more`, and the `*_was_capped` flags. One-hot encode `interaction_type`, `channel`, `region`.
- **Stratified 5-fold cross-validation** on train, validation for choosing the threshold, and the test split used once at the end.
- **Checks.** Repeat the tests on validation and run the model with and without `error_code`.
