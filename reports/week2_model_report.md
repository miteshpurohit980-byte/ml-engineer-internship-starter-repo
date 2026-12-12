# Week 2 Model Report: anomaly detection on Attenomy telemetry

Author: Mitesh (ML Engineering Intern, Cohort 2026). Data: `data/raw/attenomy_telemetry_raw.csv` (25,000 rows, 3.92% anomalies) with the Week 1 70/15/15 split (seed 42). All numbers come from files in this repo: `reports/test_metrics.json`, `reports/ablation_table.csv`, `reports/ablation_error_signal.csv`, `reports/leakage_checks.csv`, `reports/tuned_vs_baseline.csv`, `reports/error_audit.csv`, `reports/subgroup_metrics.csv`, `reports/permutation_check.csv`, and notebooks 03 and 04.

## 1. Summary

- **Recommended model:** a shallow, heavily regularised LightGBM (depth 3, 7 leaves, 200 trees, learning rate 0.014, `scale_pos_weight` 10) on the raw columns plus the `binned` feature group, followed by isotonic calibration. It is saved as `models/best_model.joblib`.
- **Honest headline:** this dataset has weak signal. The best cross-validated PR-AUC is 0.26, far from the 0.88 in the study guide. That target cannot be reached here: 3.9% of rows are anomalies, and 53% of training anomalies (362 of 685) have no error code and 40% (271 of 685) have neither an error code nor 3 or more retries, so nothing in the logged columns separates those rows from normal traffic.
- Tuned LightGBM beats the best baseline (logistic regression) on PR-AUC in cross-validation by +0.042 (95% CI [+0.023, +0.061]). On the test split the gap is inside noise (section 3).
- The engineered features give **no demonstrated lift** for the tree model (section 4). That is a result, reported with its intervals.
- Most of the model's skill comes from one column, `error_code`. Whether that column is known when the decision must be made is not answered by the data and must be confirmed with the mentor (section 6).

**How the test split was used.** The test split (3,750 rows, 147 anomalies) was not used to choose features, hyperparameters, the calibration map or the thresholds; those use the train split (cross-validation) and the validation split. `src/final_eval.py` scored the test split and wrote every test number in this report. It was run twice: the second run only added the row "raw scores" for the tuned model, and all other outputs were identical. Code was debugged on the validation split with `--dry-run`. After the test numbers were seen, nothing was changed in the model. The observation in section 3 that raw scores rank slightly better than calibrated scores is reported, not acted on.

## 2. Leak-free validation protocol

- Data starts from the raw rows with gaps kept as missing. Week 1's `clean.parquet` filled 1,032 missing session durations with the train-split median and capped outliers. Inside cross-validation that median includes the validation fold, so this pipeline redoes both steps inside each training fold (`IQRCapper`, `SimpleImputer(median)`, `StandardScaler`, one-hot encoder, feature groups). Only the split labels come from `clean.parquet`.
- Stratified 5-fold CV on the train split (17,500 rows, 685 anomalies). The pipeline is refit per fold; the validation fold feeds nothing.
- The test split is wrapped in `OneShotTestSet`, which raises if its rows are requested twice in one process.
- Seeds are pinned (42). Rerunning the pipeline gives identical numbers (largest difference 0.0). The one exception is the XGBoost rows of `reports/tuning_results.csv`, which move by up to 0.01 mean PR-AUC between runs; the LightGBM rows and the chosen model do not change. The fold-to-fold standard deviation of PR-AUC is about 0.04 because each fold holds only about 137 anomalies; that spread is a property of the data, not of reproducibility.

## 3. Metrics

Cross-validation on train (mean +- std over 5 folds; threshold 0.5 for precision, recall and F1):

| Model | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| Dummy (stratified) | 0.039 +- 0.001 | 0.498 +- 0.011 | 0.037 |
| Majority class | 0.039 | 0.500 | 0.000 |
| Logistic regression (L2) | 0.220 +- 0.030 | 0.802 +- 0.040 | 0.060 |
| kNN (k=7) | 0.078 +- 0.020 | 0.620 +- 0.029 | 0.006 |
| Decision tree (depth 6) | 0.179 +- 0.028 | 0.755 +- 0.026 | 0.138 |
| Random forest (100, balanced) | 0.187 +- 0.054 | 0.786 +- 0.031 | 0.041 |
| **Tuned LightGBM** (3x5 CV) | **0.263 +- 0.040** | 0.813 +- 0.027 | n/a |

Tuned vs logistic regression on the same 15 folds: PR-AUC +0.042, 95% CI [+0.023, +0.061], corrected p = 0.0004; ROC-AUC +0.011, CI [-0.002, +0.023] (not demonstrated). The tuned model was the best of 60 candidates chosen on these folds, so this estimate is a little optimistic.

Test split (147 anomalies; PR-AUC and ROC-AUC are threshold-free; the other columns use 0.5, and for the calibrated model its max-F1 threshold):

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion (TN / FP / FN / TP) |
|---|---|---|---|---|---|---|
| Majority class | 0.039 | 0.500 | 0.000 | 0.000 | 0.000 | 3603 / 0 / 147 / 0 |
| Logistic regression | 0.252 | 0.787 | 0.700 | 0.048 | 0.089 | 3600 / 3 / 140 / 7 |
| Decision tree | 0.191 | 0.779 | 0.435 | 0.136 | 0.207 | 3577 / 26 / 127 / 20 |
| Random forest | 0.172 | 0.768 | 0.143 | 0.007 | 0.013 | 3597 / 6 / 146 / 1 |
| Tuned LightGBM, raw scores, 0.5 | 0.262 | 0.784 | 0.197 | 0.565 | 0.292 | 3264 / 339 / 64 / 83 |
| Tuned LightGBM, calibrated, 0.147 | 0.229 | 0.808 | 0.232 | 0.469 | 0.310 | 3374 / 229 / 78 / 69 |

(The dummy and kNN rows are in `reports/test_metrics.json`.) With 147 anomalies the standard error of PR-AUC is of the order of 0.04, so on the test split the tuned model, calibrated or not, is **not shown to beat** logistic regression; the cross-validation result is the stronger evidence. Accuracy runs from 0.89 to 0.96 across the models and says nothing here. The metric to track is PR-AUC, and the answer to "why did PR-AUC stay stable while accuracy moved with the threshold" is that PR-AUC ranks rows and ignores the threshold, while accuracy is dominated by the 96% normal rows.

**Study-guide target.** PR-AUC >= 0.88 is not met and cannot be on this dataset (best 0.26 in CV, 0.26 on test). I am not claiming it.

## 4. Feature engineering and ablation

Five groups in `src/features.py`, each fit on training folds only: ratio and log features, out-of-fold target encoding of `account_id`, cyclical hour and weekday, per-account aggregates, quantile bins plus a retry bucket (full rationale in notebook 04). 3x5 repeated CV, paired folds, Nadeau-Bengio 95% intervals:

| Setup | LightGBM PR-AUC delta | LightGBM ROC-AUC delta | LogReg PR-AUC delta |
|---|---|---|---|
| + ratio | -0.009 [-0.020, +0.003] | +0.001 | +0.009 [-0.001, +0.018] |
| + target_enc | -0.006 [-0.019, +0.007] | +0.003 | -0.002 |
| + cyclical | -0.003 [-0.019, +0.013] | -0.003 | -0.003 |
| + group_agg | -0.015 [-0.032, +0.003] | +0.001 | +0.005 |
| + binned | -0.0003 [-0.008, +0.008] | +0.003 | +0.021 [-0.001, +0.043] |
| + all five | **-0.019 [-0.034, -0.004]** | +0.002 | +0.020 [-0.003, +0.042] |

**Result: no demonstrated lift** for the tree model, and the all-five set is slightly worse. For logistic regression `binned` and `ratio` help a little but no interval excludes zero. The task plan asks for a clear lift; the data do not give one, and I report that rather than a made-up gain. A sixth group built on `error_code` (rate per code, duration relative to the code's median, per-account error diversity, error plus 3+ retries) was tried afterwards (`src/error_signal_pass.py`, results in `reports/ablation_error_signal.csv`, figure `reports/figures/ablation_error_signal.png`): LightGBM -0.003 [-0.019, +0.013]; logistic regression +0.008 [+0.003, +0.014] against raw columns (ROC-AUC -0.002) and nothing on top of `binned`. By the rule written before the run it stays out of the tuned model. Only `binned` is used (it was the only group that did not lower LightGBM PR-AUC by more than 0.002).

**Leakage checks.** Without `error_code`, ROC-AUC falls from 0.81 to 0.67 and PR-AUC from 0.25 to 0.11. Under account-grouped CV (an account never sits in both train and validation) scores are the same as under plain CV (ROC-AUC 0.807 vs 0.808, PR-AUC 0.250 vs 0.253), so the model does not memorise accounts.

## 5. Explainability (TreeSHAP, test split)

Figures: `reports/figures/shap_summary.png` (beeswarm), `shap_importance_bar.png`, and local waterfalls `shap_waterfall_true_positive.png`, `_false_positive.png`, `_false_negative.png`, `_true_negative.png`. Scores are SHAP values of the raw model in log-odds.

Mean absolute SHAP: `error_code` = NONE 0.343, `payload_size_kb` 0.198, `retry_count` 0.117, then `latency_ms` 0.056 and `session_duration_sec` 0.055. Directions make domain sense: no error code lowers the score by about 0.2 and any error code raises it by about 1.5 to 2.3; large payloads and 3 or more retries raise it.

**Is the top feature spurious?** Checks: (1) shuffling `error_code` in the test rows drops PR-AUC by 0.167 +- 0.005, `payload_size_kb` by 0.068, `retry_count` by 0.046 (`reports/permutation_check.csv`); (2) the same signal appears in the Week 1 train-only analysis (22% anomaly rate with a code vs 2.3% without; Cramer's V 0.285); (3) the model keeps its score under account-grouped CV. These rule out noise and account memorisation. They do **not** rule out that `error_code` is recorded after the anomaly is decided; that needs the mentor (section 6). Also, `latency_ms` and `session_duration_sec` have non-zero SHAP values but shuffling them does not lower PR-AUC (-0.004, -0.007), so their attributions are small and not reliable.

## 6. Calibration, thresholds and operations

`scale_pos_weight` = 10 inflates raw scores: the mean raw output is 0.197 while the true rate is 0.039. Isotonic calibration fitted on the validation split (`CalibratedClassifierCV(method='isotonic', cv='prefit')`) fixes it. Test split: mean 0.040, Brier 0.069 to 0.033, expected calibration error 0.158 to 0.001 (`reports/figures/calibration_curve.png`). The cost: isotonic regression creates plateaus of tied scores (many rows share 0.0122, 0.375, 0.40, 0.615), PR-AUC drops from 0.262 to 0.229, and ROC-AUC rises from 0.784 to 0.808 because tied pairs count half.

Thresholds are on **calibrated probability**, chosen on validation and then applied to test:

| Rule | Threshold | Flagged of 3,750 | Precision | Recall | Use |
|---|---|---|---|---|---|
| Hold or block | >= 0.40 | 17 | 0.47 | 0.054 | automatic action only where a false alarm is cheap to reverse |
| Review queue (max F1) | >= 0.147 | 298 (7.9%) | 0.23 | 0.47 | human review; 4.3 reviews per true catch |
| Review band only | 0.147 to 0.40 | 281 | 0.22 | 0.42 | |
| Pass | < 0.147 | 3,452 | n/a | n/a | 78 of 147 anomalies sit here |

Never use 0.5: only a few rows reach it. The 5% budget cut (threshold 0.167) does not give 5% of traffic: it sits on the same score step as max F1, so ties flag 295 rows on test (7.9%, precision 0.23, recall 0.47) instead of about 188. The next step up (0.17) flags 136 rows on validation (3.6%), so a review budget between 3.6% and 7.9% cannot be hit with this model.

**Threshold sensitivity (validation split, `reports/threshold_sensitivity.csv`).** Calibrated scores come in steps, so neighbouring thresholds often give the same row. The table shows each cut with the step below and the step above it:

| Cut | Threshold | Flagged of 3,750 | Precision | Recall | F1 | Reviews per catch |
|---|---|---|---|---|---|---|
| Step below max F1 | 0.14 | 442 | 0.199 | 0.599 | 0.299 | 5.0 |
| Max F1 and 5% budget cuts (same step, 0.147 to 0.167) | 0.147 | 292 | 0.226 | 0.449 | 0.301 | 4.4 |
| Step above max F1 | 0.17 | 136 | 0.294 | 0.272 | 0.283 | 3.4 |
| Step below the precision cut | 0.36 | 39 | 0.487 | 0.129 | 0.204 | 2.1 |
| Precision >= 0.5 cut | 0.40 | 20 | 0.600 | 0.082 | 0.144 | 1.7 |
| Step above the precision cut | 0.41 | 15 | 0.667 | 0.068 | 0.124 | 1.5 |

These are validation numbers, where the thresholds were chosen, so the grid is not a second look at the test split.

The isotonic calibrator was fitted on the validation split and the thresholds were chosen on it too, so the validation grid is optimistic at the high cut, where few rows are flagged. At the 0.40 cut precision is 0.60 on validation (20 flagged, 12 caught) against 0.47 on test (17 flagged, 8 caught), and the test figure (the threshold table above) is the one to trust for that cut. Because the thresholds were chosen on validation, the test numbers are the honest ones: nothing about them was used to pick a cut.

**Known failure modes.**
1. Anomalies with no warning signs are missed: all 10 audited false negatives have no error code and fewer than 3 retries.
2. A row with an error code is anomalous only 22% of the time, so error-code alerts are mostly false alarms.
3. Missing `error_code` at decision time cuts the model to PR-AUC about 0.11.
4. Payloads above about 75 KB are capped inside the model (limit learned on train); extreme payloads are not told apart.
5. Calibrated scores come in steps, so ranking inside a step is arbitrary.
6. New accounts get the global rate; account features are unused in the final model.

## 7. Error audit (20 cases, `reports/error_audit.csv`)

"High confidence" is ranked by calibrated probability: the 10 highest-scored normal rows (false positives, 0.37 to 0.62) and the 10 lowest-scored anomalies (false negatives, 0.00 to 0.012). Several share the same score because of the plateaus noted above.

| Root cause | Cases | Evidence |
|---|---|---|
| FN: no visible warning (no error code, retries 0 or 1) | 10 of 10 FN | With no error code and almost no retries, every SHAP push is small and negative (`error_code` = NONE about -0.2, payload and latency about -0.1 each; payloads 1.7 to 45 KB), so the score stays at 0.00 to 0.012, yet the label says anomaly, so whatever made these rows anomalous is not in the columns the model sees |
| FP: error code, few retries, often a very large payload | 7 of 10 FP | The error code alone adds about +1.8 and a payload above the model's 75 KB cap (all seven, six of them above 95 KB raw) adds about +0.9, which gives a score of 0.40 to 0.62, but only 22% of error rows are anomalies, so most rows with this pattern are normal and these seven are among them |
| FP: error code plus 3 or more retries | 3 of 10 FP | An error code (+1.6) and 3 or more retries (`retry_count` +1.0, `retry_bucket` +0.3) stack to a score of 0.37 to 0.62, but this pattern is anomalous only 59% of the time in train, so 41% of such rows are normal and these three are among them |

**Engineering hypotheses for Week 3.**
1. *Missed anomalies live outside the logged columns.* 53% of train anomalies have no error code and 10 of 10 audited FNs look normal. Test: add per-account rolling counts over time windows (calls, retries, errors in the last hour or day, using only earlier rows) and check PR-AUC on the no-error subset.
2. *Calibration should not cost ranking.* Raw PR-AUC 0.262 vs calibrated 0.229 on test. Test: replace isotonic with sigmoid (Platt) or calibrate with cross-validation on train plus validation, and compare PR-AUC and ECE; expect PR-AUC near 0.26.
3. *Retry count 3 behaves like a rule, not a trend.* In train the anomaly rate is 19.7% at exactly 3 retries and 10.3 to 26.1% at 4 to 7, against 3.3% at 0 to 2 retries. Test: ask whether labelling uses a retry threshold; if so, a monotone retry feature will not help and a rule-based flag plus the model may.
4. *Error-code false alarms may be label noise.* Test: audit 50 error-code rows labelled normal with a domain expert before changing the model.

## 8. Subgroup audit (`reports/subgroup_metrics.csv`, threshold 0.147)

Overall: flag rate 7.9%, recall 0.47, false-positive rate 6.4%. Group sizes are small, so recall differences need intervals (Wilson 95%):

| Group | n | Anomalies | Recall | False-positive rate | Precision |
|---|---|---|---|---|---|
| Client tier: Enterprise | 532 | 19 | 0.26 [0.12, 0.49] | 0.068 | 0.125 |
| Client tier: Pro | 1,258 | 63 | 0.49 [0.37, 0.61] | 0.070 | 0.270 |
| Client tier: Starter | 1,658 | 51 | 0.49 | 0.061 | 0.203 |
| Client tier: VIP | 181 | 7 | 0.43 | 0.023 | 0.429 |
| Interaction: agent_orchestration | 640 | 23 | 0.30 [0.16, 0.51] | 0.057 | 0.167 |
| Interaction: model_inference | 563 | 21 | 0.33 [0.17, 0.55] | 0.068 | 0.159 |
| Interaction: doc_extraction | 944 | 34 | 0.59 [0.42, 0.74] | 0.069 | 0.241 |
| Region: ap-south-1 | 564 | 25 | 0.400 | 0.054 | 0.256 |
| Region: eu-central-1 | 709 | 38 | 0.500 | 0.072 | 0.284 |
| Region: us-east-1 | 1,535 | 47 | 0.511 | 0.064 | 0.200 |
| Region: us-west-2 | 942 | 37 | 0.432 | 0.062 | 0.222 |
| Channel: cli_tool | 365 | 19 | 0.474 | 0.061 | 0.300 |
| Channel: python_sdk | 1,076 | 39 | 0.487 | 0.065 | 0.221 |
| Channel: rest_api | 863 | 37 | 0.405 | 0.070 | 0.206 |
| Channel: web_app | 1,446 | 52 | 0.500 | 0.060 | 0.238 |

Reading: false-positive rates are close across region, channel and tier (0.05 to 0.07), except VIP (0.023, 4 false alarms among 174 normal rows; Fisher p = 0.02 against Enterprise, unadjusted). Recall is lower for Enterprise (0.26 vs 0.49 for Pro, p = 0.11) and for agent_orchestration and model_inference vs doc_extraction (0.30/0.33 vs 0.59, combined p = 0.04, unadjusted for the 18 groups compared). With 7 to 23 anomalies per group these are **not established gaps**, and none of the attributes is demographic. Recommendation: do not claim parity; monitor recall by tier and interaction type once more labelled data exists, and treat Enterprise and the two interaction types as the first places to look.

## 9. Week 3 plan

1. Ask the mentor whether `error_code` is available at decision time and how `is_anomaly` is defined; if not available, plan on the no-`error_code` model (PR-AUC about 0.11) and say so.
2. Try hypotheses 1 and 2 first (time-window features, calibration that keeps ranking).
3. Keep the protocol: raw rows, folds, one-shot test split, seeds, paired intervals.
4. Package the bundle (`ScoringBundle`) behind a small prediction function and keep the checksum check (`models/best_model.sha256`).

Reproduce: `pip install -r requirements.txt`, run notebooks 03 and 04 in order, then `python -m src.final_eval`. Reload the model with `joblib.load("models/best_model.joblib")` from the repo root (the pickle refers to `src.pipeline`, so `src` must be importable).
