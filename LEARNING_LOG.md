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
- My first version had too many helper layers. I rewrote it in four small commits so I can explain every line.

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
- Fixing ruff in the starter notebooks re-indented their JSON, so those diffs are noisy (see 00e56c5).
- My first cleaning code had a dataclass and an extra `_was_imputed` flag. I removed both to keep it simple (4e6ec49).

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
- My first `02_eda` notebook commit failed ruff: importing `display` shadowed a Python builtin. I fixed it in 319aa29 by ending the cells with a plain `Image(...)`.
- H1 to H3 came from looking at figures of the same train rows, so the p-values are only a first check.

**What I would do differently.** Write the hypotheses before making the figures, and confirm them on the validation split.

## Task 1.4: The 2-page memo

**What I built.** `reports/week1_insights_memo.md`, and `src/build_memo.py`, a small reportlab script that builds the PDF and fails if it is not exactly 2 pages. A test checks the page count.

**What I learned.** A business reader needs one-line explanations of the jargon, and effect size next to every p-value.

**What was hard.** Fitting text and figures into 2 pages. Only two figures (4 and 8) fit at a readable size, and page 1 has blank space at the bottom.

**What I would do differently.** Plan the page budget before writing.

## Questions for my mentor

1. **`error_code` leakage:** is the error code known at the moment we must decide if a row is an anomaly? 47% of anomalies have one, and 22.3% of rows with a code are anomalies versus 2.3% without.
2. **`client_tier` order:** is Starter < Pro < Enterprise < VIP right, and should `UNKNOWN` be lowest?
3. **Capping:** is it fine to cap with train-only 1.5 x IQR limits (2,076 payload values were capped), or should I use something else, such as wider limits or a log transform?
4. **Repeated accounts:** 1,501 accounts appear across 25,000 rows. Should one account stay in a single split, so the model cannot learn accounts by heart?
5. **Imbalance (25 to 1):** are PR-AUC and recall at a fixed precision the right metrics, and which precision should I aim for?

