"""Tests for src/pipeline.py: leakage, the one-shot test split and reproducibility."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.pipeline import (
    CLEAN_PATH,
    OneShotTestSet,
    build_pipeline,
    build_preprocessor,
    cross_validate_models,
    get_models,
    load_splits,
    score_probs,
    split_xy,
)


@pytest.fixture(scope="module")
def small_train():
    train, _, _ = load_splits(CLEAN_PATH)
    return split_xy(train.sample(4000, random_state=0).reset_index(drop=True))


def test_one_shot_test_set_raises_on_second_use():
    holder = OneShotTestSet(pd.DataFrame({"a": [1]}))
    assert len(holder.get()) == 1
    with pytest.raises(RuntimeError, match="only once"):
        holder.get()


def test_splits_use_the_week1_split_column():
    train, val, test = load_splits(CLEAN_PATH)
    assert (len(train), len(val), len(test.get())) == (17500, 3750, 3750)


def test_imputer_median_comes_from_training_rows_only():
    train = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0, np.nan], "c": ["a", "b", "a", None]}
    )
    prep = build_preprocessor(num_cols=["x"], cat_cols=["c"])
    prep.fit(train)
    imputer = prep.named_transformers_["num"].named_steps["imputer"]
    assert imputer.statistics_[0] == 2.0  # median of 1, 2, 3
    # A test row with a huge value must not change what was learned.
    prep.transform(pd.DataFrame({"x": [1e9], "c": ["a"]}))
    assert imputer.statistics_[0] == 2.0
    scaler = prep.named_transformers_["num"].named_steps["scaler"]
    assert scaler.mean_[0] == pytest.approx(2.0)


def test_pipeline_ignores_unseen_category_and_fills_missing_number():
    train = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0], "c": ["a", "b", "a", "b"], "y": [0, 1, 0, 1]}
    )
    prep = build_preprocessor(num_cols=["x"], cat_cols=["c"])
    prep.fit(train[["x", "c"]])
    out = prep.transform(pd.DataFrame({"x": [np.nan], "c": ["never_seen"]}))
    assert not np.isnan(out).any()
    assert out[0, 1:].sum() == 0  # all one-hot columns are zero for an unseen value


def test_cv_is_reproducible_within_half_a_percent(small_train):
    X, y = small_train
    models = {"lr": LogisticRegression(max_iter=500, random_state=42)}
    first, _ = cross_validate_models(models, X, y)
    second, _ = cross_validate_models(models, X, y)
    assert abs(first["lr"]["pr_auc_mean"] - second["lr"]["pr_auc_mean"]) < 0.005
    assert abs(first["lr"]["roc_auc_mean"] - second["lr"]["roc_auc_mean"]) < 0.005


def test_all_four_models_build_and_predict(small_train):
    X, y = small_train
    assert len(get_models()) == 4
    for est in get_models().values():
        pipe = build_pipeline(est).fit(X.iloc[:1500], y[:1500])
        prob = pipe.predict_proba(X.iloc[1500:1600])[:, 1]
        assert prob.shape == (100,)
        assert np.all((prob >= 0) & (prob <= 1))


def test_score_probs_returns_the_six_metrics():
    scores = score_probs([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert set(scores) == {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}
    assert scores["roc_auc"] == pytest.approx(0.75)
