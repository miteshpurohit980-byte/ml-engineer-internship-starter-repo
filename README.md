<h1 align='center'>📊 Attenomy Machine Learning Engineering Internship Starter Repository</h1>  

<h3 align='center'><i>Official starter repository, benchmark datasets, and task templates for the Attenomy ML Engineering Internship Program.</i></h3> 

> * **Organisation**: Attenomy
> * **Authors**: 
>   1. Saad Md. (#1, GitHub: @saad2134)
>   2. Isaiah Ahmed (#2, GitHub: @iahcmd)
> * **Classification**: Public. Any intern or any external person may use this.

---

## 🎯 Program Architecture & Structure

This intensive 4-week program is structured into two core phases:

1. **Trial Practice Phase (Weeks 1-2):**
   - **Week 1:** Foundations, Data Handling, Defensive Ingestion, Leak-Free Preprocessing & Statistical EDA.
   - **Week 2:** Classical Machine Learning, Feature Engineering & High-Precision Anti-Fraud Pipeline.
2. **Product Contribution Phase (Weeks 3-4):**
   - **Week 3:** Deep Learning, Vision & NLP Domain Models for **Attenomy Cortex**.
   - **Week 4:** Production Packaging, ONNX Quantization, FastAPI Microservices & Final Capstone Defense.

Official weekly roadmap specifications and learning guides are available in the [`roadmaps/`](roadmaps/) directory:
- [Week 1 Roadmap PDF](roadmaps/Attenomy_ML_Internship_Week_1_Foundations_and_Data_Engineering.pdf)
- [Week 1 Learning Materials PDF](roadmaps/Attenomy_ML_Internship_Week_1_Learning_Materials.pdf)
- [Week 2 Roadmap PDF](roadmaps/Attenomy_ML_Internship_Week_2_Classical_ML_and_Anti_Fraud_Pipeline.pdf)
- [Week 2 Learning Materials PDF](roadmaps/Attenomy_ML_Internship_Week_2_Learning_Materials.pdf)
- [Week 3 Roadmap PDF](roadmaps/Attenomy_ML_Internship_Week_3_Deep_Learning_and_Domain_Models.pdf)
- [Week 3 Learning Materials PDF](roadmaps/Attenomy_ML_Internship_Week_3_Learning_Materials.pdf)
- [Week 4 Roadmap PDF](roadmaps/Attenomy_ML_Internship_Week_4_Productionization_and_Capstone.pdf)
- [Week 4 Learning Materials PDF](roadmaps/Attenomy_ML_Internship_Week_4_Learning_Materials.pdf)

---

## 📁 Repository Scaffold

```
ml-engineer-internship/
├── data/
│   ├── raw/
│   │   └── attenomy_telemetry_raw.csv    # 25,000-row real-world telemetry dataset
│   ├── clean/                            # Target destination for clean Parquet export
│   └── DATASET_OVERVIEW.md               # 19-column schema data dictionary
├── notebooks/
│   ├── 01_cleaning.ipynb                 # Task 1.2: Guided data cleaning notebook
│   └── 02_eda.ipynb                      # Task 1.3: Guided statistical EDA notebook
├── roadmaps/                             # Complete 4-week official program PDFs
├── reports/
│   ├── figures/                          # Publication-grade chart export directory
│   ├── week1_insights_memo_template.md   # Executive insights memo template
│   └── data_dictionary_template.md       # Data governance schema documentation
├── src/
│   ├── __init__.py
│   ├── utils.py                          # Core data ingestion, health & split utilities
│   └── cleaning.py                       # Standalone CLI cleaning pipeline script
├── tests/
│   ├── __init__.py
│   └── test_utils.py                     # Full pytest test suite
├── LEARNING_LOG.md                       # Daily technical journal template
├── requirements.txt                      # Pinned Python package dependencies
├── pyproject.toml                        # Ruff linter & pytest configurations
└── README.md
```

---

## 🚀 Quick Start & Setup

### 1. Clone the Starter Repository
```bash
git clone https://github.com/attenomy/ml-engineer-internship.git
cd ml-engineer-internship
```

### 2. Configure Python Virtual Environment
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Test Suite
```bash
pytest -v
```

### 5. Check Code Style & Linting
```bash
ruff check .
```

---

## 📅 Week 1 Milestones & Deliverables

| Task | Component | Key Output | Target Day |
| :--- | :--- | :--- | :--- |
| **Task 1.1** | Repository Scaffold & Utilities | Clean repo, `src/utils.py`, `tests/test_utils.py` | Days 1-2 |
| **Task 1.2** | Data Cleaning & Normalization | `notebooks/01_cleaning.ipynb`, `data/clean/clean.parquet` | Days 2-3 |
| **Task 1.3** | Statistical EDA & Hypothesis Testing | `notebooks/02_eda.ipynb`, `reports/week1_insights_memo.md` | Days 4-5 |

---

## ⏰ Schedule, Deadlines & Mentorship Support

- **Time Commitment:** Part-time flexible (15-20 hours/week).
- **Weekly Submission Deadline:** **Friday by 11:59 PM**. Push all commits, notebooks, and reports to your personal practice repository.
- **Weekend 1-on-1 Feedback Session:** Saturday or Sunday (personalized meeting with an Attenomy ML Lead for code review and feedback).
- **45-Minute Help Escalation Rule:** When encountering a bug or blocker, investigate independently for 45-60 minutes before escalating to your mentor with:
  1. Your objective
  2. The exact error traceback
  3. Steps you already attempted to troubleshoot

---

## 📜 License
Copyright © 2026 Attenomy LLC. Licensed under the Apache License, Version 2.0.

## Reproducing the Week 2 results (this fork)

Run these from the repository root of a fresh clone of this fork. The times were measured with every step pinned to one CPU (`taskset -c 0`, in a 4-core container), so they are what a 1-CPU machine should see. Python 3.13 was used.

```bash
pip install -r requirements.txt                                                    # 30 s, package cache warm
python src/cleaning.py                                                             # 3 s
jupyter nbconvert --to notebook --execute --inplace notebooks/03_baselines.ipynb   # 23 s
jupyter nbconvert --to notebook --execute --inplace notebooks/04_tuning.ipynb      # 189 s
python -m src.final_eval                                                           # 9 s
python -m src.error_signal_pass                                                    # 23 s
python -m src.fairness_plots                                                       # 1 s
python -m src.threshold_sweep                                                      # 1 s
ruff check .                                                                       # under 1 s
python -m pytest                                                                   # 9 s
```

After the install the run takes about 4 minutes 20 seconds. Nothing beyond the repo and `pip install` is needed.

**The rule that matters.** `src/final_eval.py` is the only script that scores the test split, and it must run after notebook 04 has saved the model. Everything else uses the train and validation splits only: notebook 03 just prints the saved `reports/test_metrics.json`, the fairness figure just reads the CSV that `final_eval` wrote, and `tests/test_pipeline.py` only counts the test rows. `OneShotTestSet` stops a second request for the test rows inside one run, but running the script again re-scores the same rows and rewrites the same numbers.

**What a rerun changes.** Re-running notebook 04 rewrites `models/best_model.joblib` and its checksum (the file differs by a few bytes, the predictions on validation are identical) and the XGBoost rows of `reports/tuning_results.csv` (up to 0.01 mean PR-AUC; the LightGBM rows and the chosen model are identical). Re-running the notebooks also rewrites the notebook outputs and eight figure PNGs, which come out not pixel-identical. Every other file in `reports/`, including `test_metrics.json`, came out identical, except that `tuned_vs_baseline.csv` differs in the 16th decimal of its p-values.
