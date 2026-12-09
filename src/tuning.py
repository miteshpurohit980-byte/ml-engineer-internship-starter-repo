"""Ablation, group-CV leakage check, hyperparameter search and paired comparisons (Task 2.2).

All functions use the training split only. Model comparisons use the same folds, so the
differences are paired: fold k of model A is compared with fold k of model B.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from xgboost import XGBClassifier

from src.features import ALL_GROUPS
from src.pipeline import N_SPLITS, SEED, build_pipeline

N_REPEATS = 3


def fixed_lightgbm(seed: int = SEED) -> LGBMClassifier:
    """A small fixed LightGBM used for the ablation (not tuned, so every row is comparable)."""
    return LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def fixed_logreg(seed: int = SEED) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, random_state=seed)


def repeated_cv(seed: int = SEED, repeats: int = N_REPEATS) -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=repeats, random_state=seed)


def fold_scores(make_estimator, X, y, groups=(), drop_columns=(), cv=None, group_labels=None, seed=SEED):
    """Per-fold ROC-AUC and PR-AUC. Every fold refits the whole pipeline on its train part."""
    cv = cv or repeated_cv(seed)
    rows = []
    splits = cv.split(X, y, group_labels) if group_labels is not None else cv.split(X, y)
    for tr, va in splits:
        pipe = build_pipeline(make_estimator(), groups, drop_columns, seed).fit(X.iloc[tr], y[tr])
        prob = pipe.predict_proba(X.iloc[va])[:, 1]
        rows.append({"roc_auc": roc_auc_score(y[va], prob), "pr_auc": average_precision_score(y[va], prob)})
    return pd.DataFrame(rows)


def paired_delta(a: pd.DataFrame, b: pd.DataFrame, metric: str, n_train: int, n_test: int) -> dict:
    """Mean of (a - b) per fold with a 95% CI that corrects for overlapping training sets.

    Uses the Nadeau and Bengio (2003) corrected resampled t-test: the variance of the
    paired differences is multiplied by (1/k + n_test/n_train) instead of 1/k.
    """
    d = (a[metric] - b[metric]).to_numpy()
    k = len(d)
    var = d.var(ddof=1)
    se = np.sqrt((1.0 / k + n_test / n_train) * var)
    half = stats.t.ppf(0.975, k - 1) * se
    t_stat = d.mean() / se if se > 0 else np.inf
    p = 2 * stats.t.sf(abs(t_stat), k - 1)
    return {"delta": d.mean(), "ci_low": d.mean() - half, "ci_high": d.mean() + half, "p_value": p}


def ablation_table(make_estimator, X, y, seed: int = SEED) -> pd.DataFrame:
    """Rows: raw columns, raw plus each group, all groups, all minus each group, no error_code.

    Deltas are against the raw-columns row (for "+ group") or the all-groups row (for
    "all minus group"), on identical folds.
    """
    n_test = len(y) // N_SPLITS
    n_train = len(y) - n_test
    base = fold_scores(make_estimator, X, y, (), (), seed=seed)
    full = fold_scores(make_estimator, X, y, ALL_GROUPS, (), seed=seed)
    configs = [("raw columns only (baseline)", base, base)]
    for g in ALL_GROUPS:
        configs.append((f"raw + {g}", fold_scores(make_estimator, X, y, (g,), (), seed=seed), base))
    configs.append(("raw + all 5 groups", full, base))
    for g in ALL_GROUPS:
        rest = tuple(x for x in ALL_GROUPS if x != g)
        configs.append((f"all 5 minus {g}", fold_scores(make_estimator, X, y, rest, (), seed=seed), full))
    out = []
    for name, scores, ref in configs:
        row = {"setup": name, "roc_auc": scores["roc_auc"].mean(), "pr_auc": scores["pr_auc"].mean()}
        for metric in ("roc_auc", "pr_auc"):
            d = paired_delta(scores, ref, metric, n_train, n_test)
            row[f"{metric}_delta"] = d["delta"]
            row[f"{metric}_delta_ci"] = f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
        out.append(row)
    return pd.DataFrame(out)


def leakage_checks(make_estimator, X, y, groups, seed: int = SEED) -> pd.DataFrame:
    """error_code ablation and account-grouped CV, for one feature setup.

    * With and without ``error_code``: how much of the score depends on a column that may
      not be known at decision time.
    * Stratified CV (same account can sit in train and validation) versus
      StratifiedGroupKFold by ``account_id`` (an account never crosses folds). A big drop
      under grouped CV would mean the model memorises accounts.
    """
    account = X["account_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    setups = [
        ("stratified CV, with error_code", skf, None, ()),
        ("stratified CV, without error_code", skf, None, ("error_code",)),
        ("account-grouped CV, with error_code", sgkf, account, ()),
        ("account-grouped CV, without error_code", sgkf, account, ("error_code",)),
    ]
    rows = []
    for name, cv, labels, drop in setups:
        s = fold_scores(make_estimator, X, y, groups, drop, cv=cv, group_labels=labels, seed=seed)
        rows.append(
            {
                "setup": name,
                "roc_auc": s["roc_auc"].mean(),
                "roc_auc_std": s["roc_auc"].std(ddof=1),
                "pr_auc": s["pr_auc"].mean(),
                "pr_auc_std": s["pr_auc"].std(ddof=1),
            }
        )
    return pd.DataFrame(rows)


def lightgbm_space() -> dict:
    return {
        "clf__learning_rate": stats.loguniform(0.01, 0.2),
        "clf__max_depth": [3, 4, 5, 6, -1],
        "clf__num_leaves": [7, 15, 31],
        "clf__n_estimators": [100, 200, 300, 500],
        "clf__subsample": stats.uniform(0.6, 0.4),
        "clf__colsample_bytree": stats.uniform(0.5, 0.5),
        "clf__min_child_samples": [20, 40, 80, 120],
        "clf__reg_alpha": stats.loguniform(1e-3, 10),
        "clf__reg_lambda": stats.loguniform(1e-1, 50),
        "clf__scale_pos_weight": [1.0, 5.0, 10.0, 24.0],
    }


def xgboost_space() -> dict:
    return {
        "clf__learning_rate": stats.loguniform(0.01, 0.2),
        "clf__max_depth": [2, 3, 4, 5, 6],
        "clf__n_estimators": [100, 200, 300, 500],
        "clf__subsample": stats.uniform(0.6, 0.4),
        "clf__colsample_bytree": stats.uniform(0.5, 0.5),
        "clf__min_child_weight": [1, 3, 5, 10],
        "clf__reg_alpha": stats.loguniform(1e-3, 10),
        "clf__reg_lambda": stats.loguniform(1e-1, 50),
        "clf__scale_pos_weight": [1.0, 5.0, 10.0, 24.0],
    }


def make_xgboost(seed: int = SEED, scale_pos_weight: float = 1.0) -> XGBClassifier:
    return XGBClassifier(
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
        eval_metric="aucpr",
        subsample=0.8,
        scale_pos_weight=scale_pos_weight,
        verbosity=0,
    )


def random_search(estimator, space, X, y, groups, n_iter: int = 30, seed: int = SEED):
    """RandomizedSearchCV on the training split, optimising PR-AUC (average precision).

    The whole pipeline (features, preprocessing, model) is refit for every candidate and
    every fold, so the search cannot see the validation part of any fold.
    """
    pipe = build_pipeline(estimator, groups, (), seed)
    search = RandomizedSearchCV(
        pipe,
        space,
        n_iter=n_iter,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
        refit="pr_auc",
        cv=StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed),
        random_state=seed,
        n_jobs=1,
        error_score="raise",
    )
    return search.fit(X, y)
