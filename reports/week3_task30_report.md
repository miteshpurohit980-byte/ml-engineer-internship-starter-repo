# Week 3, Task 3.0 report

Branch `claude/week3-task30`, from `main` at e9b36a6. One commit per change.

## What changed in each commit

| Commit | Change |
|---|---|
| a26b859 `fix:` | `tests/test_final.py` builds the fresh-session environment with `fresh_session_env()`, which keeps `os.environ` and puts `.` first on `PYTHONPATH`. Two tests cover the helper. |
| e1c8681 `fix:` | Notebook 04 compares uncalibrated, isotonic and sigmoid on validation, ships sigmoid and re-picks the three thresholds. Regenerated `models/best_model.joblib`, `.sha256`, `best_model_meta.json` (adds `calibration_method`) and wrote `reports/calibration_methods.csv`. |
| cfbc60b `feat:` | `src/final_eval.py` names the calibration method from the bundle in the figure, and in the same single pass over the test split scores an isotonic calibrator fitted on validation. `test_metrics.json` has a `calibration_methods` block and `calibration_methods.csv` has the test rows. Outputs that depend on the calibrated scores were regenerated. |
| 3b0b504 `feat:` | `src/rolling_check.py`, `tests/test_rolling_check.py`, `reports/rolling_feature_check.csv`. |

The re-run kept the same winner (LightGBM), the same hyperparameters and the same feature group (`binned`) as before, so nothing in Week 2's model choice moved. Only the calibrator and the thresholds did.

Files that only moved because a notebook or script was re-run were reverted with `git checkout --` and not committed: `reports/tuned_vs_baseline.csv`, `reports/tuning_results.csv` (notebook 04), and four SHAP figures whose data did not change (`shap_importance_bar.png`, `shap_summary.png`, `shap_waterfall_true_positive.png`, `shap_waterfall_true_negative.png`). Notebook 04 touched none of the Week 1 EDA figures, `ablation_table.csv` or `leakage_checks.csv`.

## Calibration, before and after

Before is isotonic (Week 2), after is sigmoid (shipped now).

Validation split (`reports/calibration_methods.csv`):

| Method | Fit | PR-AUC | ROC-AUC | Brier | ECE |
|---|---|---|---|---|---|
| uncalibrated | none | 0.2400 | 0.7905 | 0.0686 | 0.1554 |
| isotonic | two-fold halves | 0.1960 | 0.7906 | 0.0338 | 0.0050 |
| isotonic | full fit, in-sample | 0.2316 | 0.8129 | 0.0326 | 0.0000 |
| sigmoid | two-fold halves | 0.2276 | 0.7900 | 0.0334 | 0.0100 |
| sigmoid | full fit, in-sample | 0.2400 | 0.7905 | 0.0334 | 0.0091 |

Test split, calibrators fitted on validation, scored once:

| Method | PR-AUC | ROC-AUC | Brier | ECE |
|---|---|---|---|---|
| uncalibrated | 0.2616 | 0.7841 | 0.0693 | 0.1582 |
| isotonic (before) | 0.2287 | 0.8084 | 0.0328 | 0.0011 |
| sigmoid (after) | 0.2616 | 0.7841 | 0.0329 | 0.0080 |

Sigmoid removes the ranking cost: its PR-AUC equals the uncalibrated model's. The Brier score is the same as isotonic. It is worse on calibration error (0.008 against 0.001) and on ROC-AUC (0.784 against 0.808). With 147 test positives these gaps are small, but the tie mechanism behind the isotonic PR-AUC loss is real. The full-fit rows are scored on the rows they were fitted on, so they are optimistic.

Thresholds on validation, and the same thresholds on test:

| Threshold | Before (isotonic) | After (sigmoid) |
|---|---|---|
| max F1, validation | 0.1467, 292 flagged | 0.1462, 292 flagged |
| precision at least 0.5, validation | 0.400, 20 flagged, recall 0.082 | 0.362, 30 flagged, recall 0.102 |
| 5% budget, validation | 0.1667, 292 flagged | 0.2062, 188 flagged |
| max F1, test | precision 0.232, recall 0.469, 298 flagged | precision 0.232, recall 0.469, 298 flagged |
| precision at least 0.5, test | precision 0.471, recall 0.054, 17 flagged | precision 0.538, recall 0.095, 26 flagged |
| 5% budget, test | precision 0.234, recall 0.469, 295 flagged | precision 0.280, recall 0.320, 168 flagged |

The 5% budget threshold now behaves like a budget (about 5% of rows) because sigmoid scores have almost no ties.

## Rolling check on rows with no error code

`src/rolling_check.py`. For each account, rows are in time order and every feature reads only strictly earlier rows: the data is shifted by one row before any window is applied, and the 60-minute count excludes the current call. A call at the same time as another is rejected. The first call of an account has no history, so it is never flagged. Cuts are the 95th percentile of each signal over normal no-error validation rows, and the check is scored on the test split.

Test split, rows with `error_code` NONE: 78 anomalies, 3,371 normal rows. The model's own misses with no error code: 74 of the 78 (at the max-F1 threshold).

| Signal | Cut | Anomalies flagged | False-positive rate | Model misses caught |
|---|---|---|---|---|
| mean retry_count, previous 5 calls | 1.40 | 5 of 78 | 3.7% | 5 of 74 |
| latency over previous-10 median | 2.53 | 4 of 78 | 4.0% | 3 of 74 |
| calls in previous 60 minutes | 0 | 2 of 78 | 2.6% | 2 of 74 |
| payload over previous-10 median | 7.00 | 13 of 78 | 5.3% | 13 of 74 |
| any of the four | | 24 of 78 | 14.6% | 23 of 74 |

Finding: almost nothing. The anomaly rate among these rows is 2.3%. The payload signal is the only one with a visible lift (16.7% of anomalies caught at 5.3% false positives, about 3 times the base rate). Retry mean (6.4% of anomalies at 3.7% false positives) and latency (5.1% at 4.0%) are only slightly above chance, and the 60-minute call count is at chance (2.6% against 2.6%). Combining the signals reaches 31% of the anomalies but flags 14.6% of normal rows, which is too noisy to use as an alert. Past-only rolling views of an account do not make the quiet anomalies visible. Only 2.3% of consecutive calls of one account are within 60 minutes of each other, so the short windows have little to work with.

## Checks

- `ruff check .`: All checks passed.
- `python -m pytest`: 76 passed (3 warnings).
