"""Modelling pipeline: capping, imputing, scaling and encoding inside one scikit-learn Pipeline."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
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

from src.cleaning import clean_rows
from src.features import TARGET, FeatureBuilder
from src.utils import load_data

SEED = 42
N_SPLITS = 5
RAW_PATH = "data/raw/attenomy_telemetry_raw.csv"
CLEAN_PATH = "data/clean/clean.parquet"  # used only for its `split` column

NUM_COLS = [
    "session_duration_sec",
    "payload_size_kb",
    "latency_ms",
    "retry_count",
]
CAP_COLS = ["session_duration_sec", "payload_size_kb", "latency_ms"]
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


def load_modelling_frame(raw_path: str = RAW_PATH, clean_path: str = CLEAN_PATH) -> pd.DataFrame:
    """Raw rows with the Week 1 row fixes (nothing learned), plus the Week 1 ``split`` label."""
    raw = load_data(raw_path)
    rows = clean_rows(raw)
    split = pd.read_parquet(clean_path, columns=["transaction_id", "split"])
    split["transaction_id"] = split["transaction_id"].astype(str)
    rows["transaction_id"] = rows["transaction_id"].astype(str)
    frame = rows.merge(split, on="transaction_id", how="inner", validate="one_to_one")
    if len(frame) != len(rows):
        raise ValueError("Some rows have no split label in clean.parquet")
    frame["split"] = frame["split"].astype(str)
    frame["retry_count"] = frame["retry_count"].astype(int)
    for col in CAT_COLS:
        frame[col] = frame[col].astype(str).astype(object)
    return frame


def load_splits(raw_path: str = RAW_PATH, clean_path: str = CLEAN_PATH):
    """Return (train, val, test) from the Week 1 split. Test is wrapped as one-shot."""
    df = load_modelling_frame(raw_path, clean_path)
    parts = {name: df[df["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    return parts["train"], parts["val"], OneShotTestSet(parts["test"])


def split_xy(frame: pd.DataFrame):
    return frame.drop(columns=[TARGET]), frame[TARGET].to_numpy()


class IQRCapper(BaseEstimator, TransformerMixin):
    """Clip values to Q1 - 1.5 IQR and Q3 + 1.5 IQR, learned in ``fit``. NaN stays NaN."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.low_ = q1 - 1.5 * iqr
        self.high_ = q3 + 1.5 * iqr
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

    def set_output(self, *, transform=None):
        return self


def _numeric_columns(df) -> list[str]:
    return list(df.select_dtypes(include=np.number).columns)


def _capped_columns(df) -> list[str]:
    return [c for c in _numeric_columns(df) if c in CAP_COLS]


def _other_numeric_columns(df) -> list[str]:
    return [c for c in _numeric_columns(df) if c not in CAP_COLS]


def _text_columns(df) -> list[str]:
    return list(df.select_dtypes(include=["object", "string", "category"]).columns)


def build_preprocessor(num_cols=None, cat_cols=None) -> ColumnTransformer:
    """Cap, impute and scale the numbers; impute and one-hot encode the text. No lists: pick by dtype."""

    def num_steps(capped: bool) -> Pipeline:
        steps = [("capper", IQRCapper())] if capped else []
        steps += [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        return Pipeline(steps)

    if num_cols is None:
        capped_sel, other_sel = _capped_columns, _other_numeric_columns
    else:
        capped_sel = [c for c in num_cols if c in CAP_COLS]
        other_sel = [c for c in num_cols if c not in CAP_COLS]
    cat_sel = cat_cols if cat_cols is not None else _text_columns
    transformers = [
        ("num_capped", num_steps(True), capped_sel),
        ("num", num_steps(False), other_sel),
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
    ]
    return ColumnTransformer(transformers=transformers, remainder="drop")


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
    """Stratified CV on the training split. Returns (mean and std of each metric, out-of-fold probabilities)."""
    cv = cv or make_cv(seed)
    summary, oof = {}, {}
    for name, est in models.items():
        fold_scores = []
        prob = np.zeros(len(y))
        for tr, va in cv.split(X, y):
            pipe = build_pipeline(clone(est), groups, drop_columns, seed)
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


def confusion_from_probs(y_true, prob, threshold: float = 0.5):
    """2x2 matrix [[TN, FP], [FN, TP]]."""
    return confusion_matrix(y_true, (np.asarray(prob) >= threshold).astype(int), labels=[0, 1])


def oof_probabilities(pipe, X, y, seed: int = SEED):
    """Out-of-fold probabilities of one pipeline."""
    return cross_val_predict(pipe, X, y, cv=make_cv(seed), method="predict_proba")[:, 1]


@dataclass
class ScoringBundle:
    """What models/best_model.joblib holds: pipeline, calibrator and threshold."""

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
