# Intern Engineering Reflection Journal

**Intern:** Mitesh (student)  
**Repository:** my local fork of the Attenomy ML Engineer Internship starter repo  
**Cohort:** ML Engineer Internship (Cohort 2026), Week 1  

AI tools were used in some places. I read and ran every step myself, and this log only describes what is in the repo and the notebook outputs.

---

## Task 1.1: Utilities and the split (`src/utils.py`)

**What I built.** `load_data` (CSV, JSON, Parquet, clear errors, required columns), `summarize_dataframe_health`, `detect_outliers_iqr` and `train_val_test_split(df, ratios, seed, stratify_col)`. The tests cover an empty file, a missing file, a wrong extension, a missing column, split sizes, no overlap, the same seed giving the same rows, and the 3.92% anomaly rate in every split.

**What I learned.**
- Split first, then compute anything from the data (medians, caps, scalers). If val and test rows are inside those numbers, they leak into training and the score looks better than real life.
- Stratifying keeps the rare class (3.92% anomalies) at the same share in train, val and test.

**What was hard.**
- When I started, the starter repo had 1 failing test ("array is read-only" in the old split) and 61 ruff errors. Checking out `main` shows both. I replaced the hand-made split with scikit-learn's `train_test_split`.
- `requirements.txt` pins `numpy<2`, but `pyarrow` had no cap. The newest pyarrow (26) would not import with numpy 1.26.4, so Parquet failed. My first fix capped pyarrow below 22, which was a guess. Later I tested 22 to 25 (they import and write a Parquet file with numpy 1.26.4) and moved the cap to below 26. I only tested import and a small write.
- My first version had too many helper layers. I rewrote it in six small commits so I can explain every line.

**What I would do differently.** Run pytest and ruff on the untouched starter first and write the results down. Read the version pins before installing.

## Task 1.2: Cleaning and the data dictionary (`src/cleaning.py`)

**What I built.** A pipeline that fixes rows first (bad or repeated ids, UTC timestamps, channel spelling, blank text, negative durations), then splits 70/15/15, learns medians and IQR limits from train only, applies them to all three splits and saves `data/clean/clean.parquet` with a `split` column. I also wrote `reports/data_dictionary.md` and `notebooks/01_cleaning.ipynb`.

**What I learned.**
- The notebook prints both numbers: the train median of `session_duration_sec` is 130.1 and the all-rows median is 130.9. Here the gap is small, but the rule is what keeps val and test clean.
- A blank `error_code` means "no error", so it became `NONE`. A blank `client_tier` became `UNKNOWN`.
- I capped extreme values instead of deleting them, and kept `*_was_capped` flags so the information is not lost.
- Parquet was 663 KB and the CSV copy was 3,052 KB, and Parquet keeps the column types.

**What was hard.**
- The raw file had no duplicates, no bad ids and no bad timestamps, so I tested those rules on small made-up tables.
- Filling 1,032 gaps with one median made a spike at 130.1 s in the session duration histogram (figure 1).
- Fixing ruff in the starter notebooks re-indented their JSON, so those diffs are noisy (see c40b576 and 97fa144).
- My first cleaning code had a dataclass and an extra `_was_imputed` flag. I removed both to keep it simple (fda4885).

**What I would do differently.** Think about artificial spikes before choosing one constant to fill gaps.

## Task 1.3: Figures, hypotheses and EDA

**What I built.** `src/plots.py` makes 8 figures from the train split only. `src/stats_tests.py` has the chi-square and Mann-Whitney helpers. `notebooks/02_eda.ipynb` states 6 hypotheses, tests 5 formally and only describes the hour-of-day one.

**What I learned.**
- A chi-square test needs expected counts of at least 5. The smallest expected counts were 56.6, 28.1 and 69.9, so the rule holds.
- A tiny p-value is not a big effect. Latency gave p = 0.0028, but the rank-biserial effect was only 0.067 (53.4% versus 50%). Error code gave Cramer's V = 0.285.
- With 25 normal rows for each anomaly, "always say normal" scores 96% accuracy and finds nothing.
- Capping piles values at the limit. Figure 1 shows spikes at the caps, and 8.2% of payload rows tie at 75 KB, which matters for Mann-Whitney.
- With 5 tests, the Bonferroni threshold is 0.05 / 5 = 0.01.

**What was hard.**
- My first `02_eda` notebook commit failed ruff: importing `display` shadowed a Python builtin. I fixed it in 8a9eb5b by ending the cells with a plain `Image(...)`.
- H1 to H3 came from looking at figures of the same train rows, so the p-values are only a first check.

**What I would do differently.** Write the hypotheses before making the figures, and confirm them on the validation split.

## Task 1.4: The 2-page memo

**What I built.** `reports/week1_insights_memo.md`, and `src/build_memo.py`, a small reportlab script that builds the PDF and fails if it is not exactly 2 pages. A test checks the page count.

**What I learned.** A business reader needs one-line explanations of the jargon, and effect size next to every p-value.

**What was hard.** Fitting text and figures into 2 pages. Only two figures (4 and 8) fit at a readable size, and page 1 has blank space at the bottom.

**What I would do differently.** Plan the page budget before writing.

## Task 2.1: A leak-free pipeline and the baseline floor

**What I built.** `src/pipeline.py`: a ColumnTransformer that caps outliers with `IQRCapper`, imputes the median, scales and one-hot encodes, all inside the pipeline so every step is fit on the training fold. `OneShotTestSet` wraps the test rows and raises if they are asked for twice. `notebooks/03_baselines.ipynb` runs Dummy, majority, logistic regression, kNN (k=7), a depth-6 tree and a balanced random forest with stratified 5-fold CV.

**What I learned.**
- Week 1's median imputation used the train split, but inside cross-validation the validation fold's rows were part of "train", so the 1,032 gaps were filled with a number the fold's model was not supposed to see. Rebuilding from the raw rows moved the imputer and the caps inside the fold (5480066).
- With 3.9% anomalies, accuracy is useless: "always normal" scores 96%. PR-AUC and recall at a fixed precision are the numbers that move.
- The honest baseline floor is PR-AUC 0.039 for Dummy and majority and 0.220 for logistic regression. kNN at k=7 falls to 0.078, because 15 raw columns with different units make a distance meaningless.
- Fold-to-fold PR-AUC standard deviation is about 0.04 with 137 anomalies per fold. Any smaller "improvement" needs a paired interval, not a single number.

**What was hard.** Getting the notebook to prove the leakage fix instead of claiming it: fold 1 now shows the median it learned and the number of gaps it filled, and those numbers differ per fold (dff4e9c, 8bc1903).

**What I would do differently.** Write the one-shot guard before the first test run, not after the first accident.

## Task 2.2: Five feature groups, and the ablation that said no

**What I built.** `src/features.py` with ratio and log features, out-of-fold target encoding for `account_id`, cyclical hour and weekday, per-account aggregates and quantile bins. `src/tuning.py` with the paired ablation, the account-grouped CV check and the Nadeau-Bengio interval. `notebooks/04_tuning.ipynb` reports all of it.

**What I learned.**
- Out-of-fold target encoding is the only safe way to encode a 1,501-level account column. Encoding on the whole fold puts the row's own label into its feature.
- The ablation is a negative result: all five groups together cost the tree model 0.019 PR-AUC (CI [-0.034, -0.004]). `binned` is the only group that is not harmful. For logistic regression `binned` and `ratio` help by about 0.02, but no interval excludes zero.
- A sixth group built on `error_code` (rate per code, duration relative to the code's median, account error diversity, error plus 3+ retries) also failed the rule I wrote before running it: LightGBM -0.003 [-0.019, +0.013]. It helps only the linear model, +0.008 [+0.003, +0.014] against raw columns (6e842f1).
- Fixing the acceptance rule before the pass is what let me report a negative result honestly instead of hunting for a specification that looked good.
- Grouping by account does not change the scores (ROC-AUC 0.807 against 0.808), so the model was not memorising accounts. Dropping `error_code` costs 0.14 ROC-AUC, which is where the signal actually lives.

**What was hard.** Keeping the interval honest. With 15 folds that share training rows, a plain t-test on the fold deltas is too optimistic, so the Nadeau-Bengio correction is needed.

**What I would do differently.** Try the sixth group before the five, since the one column that matters was already visible in Week 1.

## Task 2.3: Tuning, calibration, and a test split I only read

**What I built.** A randomized search over LightGBM and XGBoost (60 candidates, train split only), isotonic calibration fitted on the validation split, three operating thresholds, TreeSHAP figures, a 20-case error audit, a subgroup table and `reports/week2_model_report.md`.

**What I learned.**
- Tuned LightGBM beats logistic regression on PR-AUC by 0.042 (CI [+0.023, +0.061]) in cross-validation, but on the test split the gap is inside noise (0.262 against 0.252 with 147 anomalies). The cross-validation result is the evidence; the test number is a check.
- `scale_pos_weight=10` inflates the raw scores (mean 0.197 against a 3.9% base rate). Isotonic calibration fixes the level (Brier 0.069 to 0.033, expected calibration error 0.158 to 0.001) and costs ranking, because the tied plateaus drop PR-AUC from 0.262 to 0.229.
- PR-AUC >= 0.88 is not reachable here: 53% of training anomalies carry no error code, so they look exactly like normal traffic.
- Ranking by calibrated probability put 9 of the 10 audited false negatives on one plateau (0.0122) and the tenth at 0.0. That is a calibration artefact, not 10 separate mistakes.

**What was hard.** Saying plainly that the engineered features did not help. The task asked for a lift; the honest answer, with intervals, is a negative one.

**What I would do differently.** Choose the calibration method by cross-validation on train plus validation, so the ranking cost shows up before the test split is scored.

## Task 3.0: Sigmoid instead of isotonic, and a rolling check that mostly says no (23 Dec)

**What I built.** Three fixes on the Week 2 model. A test helper that keeps the inherited environment. Sigmoid (Platt) calibration in place of isotonic, with `src/final_eval.py` scoring both on the test split in one pass. `src/rolling_check.py`, a past-only rolling view of each account, tested on the anomalies that have no `error_code`.

**What I learned.**
- Calibration should not cost ranking. Isotonic gave the same Brier score as sigmoid (0.0328 against 0.0329 on test) but cut PR-AUC from 0.262 to 0.229, because it flattens scores into ties. Sigmoid keeps the order of the scores, so its PR-AUC is the raw 0.262.
- The price of sigmoid is a worse calibration error on test (0.008 against 0.001). Isotonic also scores a higher ROC-AUC on test (0.808 against 0.784), so "sigmoid is better" is only true for PR-AUC, the metric this project is judged on.
- A guard on the tuned winner is cheap and worth having: I re-ran the notebook and checked that the model and hyperparameters were identical before committing, because Week 2 was already submitted against them.
- To make causality true in code and not in a comment, shift the data by one row before any rolling window and then test it: change one row's values and check that its own features and every earlier row stay the same.
- The rolling signals catch very little. The best one (payload against the last 10 calls) flags 13 of 78 no-error anomalies at a 5.3% false-positive rate. Retry mean and latency are only slightly above chance, and calls in the last 60 minutes is at chance.

**What was hard.** Reporting the rolling check as a mostly negative result. Combining all four signals reaches 24 of 78, but at a 14.6% false-positive rate, which is too noisy to act on.

**What I would do differently.** Write the one-line "what would make me stop" check, such as the hyperparameter comparison, before starting the re-run and not after.

## Task 3.1: A neural network from scratch, and why it loses to boosted trees here (24 Dec)

**What I built.** `src/nn_from_scratch.py`, a two-layer MLP in NumPy with ReLU, softmax, cross-entropy and backpropagation written by hand. Notebook 05 trains the same network in PyTorch, then trains an MLP on the repo's tabular features in six tracked runs and compares it with the tuned LightGBM on the validation split.

**What I learned.**
- The gradient check is the proof that backprop is right: all four tensors match two-sided finite differences, worst relative error 7.3e-11 against a limit of 1e-5. The test asserts it, so it cannot drift silently.
- With the same data, the same starting weights and AdamW in both, the NumPy and PyTorch loss curves differ by 1.7e-16. The only thing that has to be copied across is the starting weights, because the two libraries draw random numbers differently.
- The MLP does not beat LightGBM on PR-AUC: 0.229 for the best run against 0.240. ROC-AUC is level at about 0.79. With 147 validation positives the gap is inside the noise, so I report it as "no better" and not as "worse".
- Overfitting starts early: the validation loss is lowest at epoch 4 to 10 and then rises. Early stopping was the cheapest fix and gave the best run. Dropout 0.5 helped on its own but did not add anything on top of early stopping.
- The learning rate was the setting that mattered most: 0.01 instead of 0.001 cost 0.05 PR-AUC. That sensitivity is part of why an MLP needs more tuning than a shallow tree.

**What was hard.** MLflow 3 refuses its plain file store, so I logged to a local SQLite file and kept the CSV with every run's config as the committed record.

**What I would do differently.** Hold out part of the training rows for early stopping, so the validation split stays clean for the comparison with LightGBM.

## Questions for my mentor

1. **`error_code` leakage:** is the error code known at the moment we must decide if a row is an anomaly? 47% of anomalies have one, and 22.3% of rows with a code are anomalies versus 2.3% without.
2. **`client_tier` order:** is Starter < Pro < Enterprise < VIP right, and should `UNKNOWN` be lowest?
3. **Capping:** is it fine to cap with train-only 1.5 x IQR limits (2,076 payload values were capped), or should I use something else, such as wider limits or a log transform?
4. **Repeated accounts:** 1,501 accounts appear across 25,000 rows. Should one account stay in a single split, so the model cannot learn accounts by heart?
5. **Imbalance (25 to 1):** are PR-AUC and recall at a fixed precision the right metrics, and which precision should I aim for?
