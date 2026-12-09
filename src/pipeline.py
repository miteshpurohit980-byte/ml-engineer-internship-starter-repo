"""Leak-free modelling pipeline for the anomaly task (Week 2, Task 2.1).

Rules this module enforces:

* Imputer, scaler and one-hot encoder live INSIDE a scikit-learn ``Pipeline``. Calling
  ``cross_validate`` or ``fit`` on the pipeline refits all of them on the training part
  of each fold only (see ``cross_validate_models``, the one line that does it).
* The split comes from the ``split`` column made in Week 1. Nothing here makes a new split.
* The test split is wrapped in ``OneShotTestSet``. It hands the rows over once and raises
  on a second request, so "touched exactly once" is enforced by code, not by promise.
* Every random choice takes ``SEED``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import TARGET, FeatureBuilder

SEED = 42
N_SPLITS = 5
CLEAN_PATH = "data/clean/clean.parquet"

NUM_COLS = [
    "session_duration_sec",
    "payload_size_kb",
    "latency_ms",
    "retry_count",
    "latency_ms_was_capped",
    "payload_size_kb_was_capped",
    "session_duration_sec_was_capped",
]
CAT_COLS = ["interaction_type", "channel", "error_code", "client_tier", "region"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


class OneShotTestSet:
    """Holds the test rows and lets them out exactly once."""

    def __init__(self, frame: pd.DataFrame):
        self._frame = frame
        self._used = False

    def get(self) -> pd.DataFrame:
        if self._used:
            raise RuntimeError("The test split was already used. It may be touched only once.")
        self._used = True
        return self._frame


def load_splits(path: str = CLEAN_PATH):
    """Return (train, val, test) using the Week 1 ``split`` column. Test is one-shot."""
    df = pd.read_parquet(path)
    parts = {name: df[df["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    for col in ("interaction_type", "channel", "error_code", "client_tier", "region"):
        parts = {k: v.assign(**{col: v[col].astype(str)}) for k, v in parts.items()}
    return parts["train"], parts["val"], OneShotTestSet(parts["test"])


def split_xy(frame: pd.DataFrame):
    return frame.drop(columns=[TARGET]), frame[TARGET].to_numpy()


def build_preprocessor(num_cols=None, cat_cols=None) -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding as one ColumnTransformer.

    With no column lists it picks numeric and text columns by dtype, which is what the
    engineered-feature pipelines need. Unseen categories are ignored at predict time.
    """
    num_sel = num_cols if num_cols is not None else make_column_selector(dtype_include=np.number)
    cat_sel = cat_cols if cat_cols is not None else make_column_selector(dtype_include=object)
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_sel,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_sel,
            ),
        ],
        remainder="drop",
    )


def build_pipeline(estimator, groups=(), drop_columns=(), seed: int = SEED) -> Pipeline:
    """FeatureBuilder -> preprocessor -> estimator. No groups gives the plain baseline setup."""
    return Pipeline(
        [
            ("features", FeatureBuilder(groups=tuple(groups), drop_columns=tuple(drop_columns), seed=seed)),
            ("prep", build_preprocessor()),
            ("clf", estimator),
        ]
    )


def get_baselines(seed: int = SEED) -> dict:
    return {
        "Dummy (stratified)": DummyClassifier(strategy="stratified", random_state=seed),
        "Majority class": DummyClassifier(strategy="most_frequent"),
    }


def get_models(seed: int = SEED) -> dict:
    """The four classical models named in the task plan."""
    return {
        "LogisticRegression (L2)": LogisticRegression(
            penalty="l2", C=1.0, max_iter=1000, random_state=seed
        ),
        "kNN (k=7)": KNeighborsClassifier(n_neighbors=7),
        "DecisionTree (depth 6)": DecisionTreeClassifier(max_depth=6, random_state=seed),
        "RandomForest (100, balanced)": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=seed, n_jobs=1
        ),
    }


def score_probs(y_true, prob, threshold: float = 0.5) -> dict:
    """All six metrics. Accuracy, precision, recall and F1 use ``threshold``."""
    pred = (np.asarray(prob) >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
    }


def make_cv(seed: int = SEED) -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)


def cross_validate_models(models: dict, X, y, groups=(), drop_columns=(), seed: int = SEED, cv=None):
    """Stratified 5-fold CV on the TRAINING split only.

    Returns (summary, oof) where summary has mean and std of each metric across folds and
    oof holds the out-of-fold probabilities of every training row.

    The leak-free part is ``pipe.fit(X.iloc[tr], ...)`` below: the imputer median, the
    scaler mean and std and the one-hot categories are all learned from ``tr`` (the
    training part of the fold) and only applied to ``va``.
    """
    cv = cv or make_cv(seed)
    summary, oof = {}, {}
    for name, est in models.items():
        fold_scores = []
        prob = np.zeros(len(y))
        for tr, va in cv.split(X, y):
            pipe = build_pipeline(_clone(est), groups, drop_columns, seed)
            pipe.fit(X.iloc[tr], y[tr])
            prob[va] = pipe.predict_proba(X.iloc[va])[:, 1]
            fold_scores.append(score_probs(y[va], prob[va]))
        table = pd.DataFrame(fold_scores)
        summary[name] = {
            **{f"{m}_mean": table[m].mean() for m in METRICS},
            **{f"{m}_std": table[m].std(ddof=1) for m in METRICS},
        }
        summary[name]["folds"] = table
        oof[name] = prob
    return summary, oof


def _clone(est):
    from sklearn.base import clone

    return clone(est)


def confusion_from_probs(y_true, prob, threshold: float = 0.5):
    """2x2 matrix [[TN, FP], [FN, TP]]."""
    return confusion_matrix(y_true, (np.asarray(prob) >= threshold).astype(int), labels=[0, 1])


def oof_probabilities(pipe, X, y, seed: int = SEED):
    """Out-of-fold probabilities for one pipeline (helper for calibration plots)."""
    return cross_val_predict(pipe, X, y, cv=make_cv(seed), method="predict_proba")[:, 1]


@dataclass
class ScoringBundle:
    """What models/best_model.joblib holds: a fitted pipeline, a calibrator and a threshold.

    ``predict_proba`` takes a DataFrame with the cleaned columns (the same columns as
    data/clean/clean.parquet, target optional) and returns calibrated probabilities.
    """

    pipeline: Pipeline
    calibrator: object
    threshold: float
    thresholds: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = X.drop(columns=[TARGET], errors="ignore").copy()
        for col in CAT_COLS:
            X[col] = X[col].astype(str)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.calibrator.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)
