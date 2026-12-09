"""Unit tests for src/features.py: one or more checks per feature group."""

import numpy as np
import pandas as pd
import pytest

from src.features import (
    ALL_GROUPS,
    AccountAggregates,
    BinnedFeatures,
    CyclicalTime,
    FeatureBuilder,
    OutOfFoldTargetEncoder,
    RatioFeatures,
)


def tiny_frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "transaction_id": [f"TRX_{i:06d}" for i in range(n)],
            "account_id": [f"ACT_{i % 6}" for i in range(n)],
            "timestamp": pd.date_range("2026-09-01", periods=n, freq="37min", tz="UTC"),
            "session_duration_sec": rng.uniform(10, 300, n),
            "payload_size_kb": rng.uniform(1, 50, n),
            "latency_ms": rng.uniform(20, 150, n),
            "retry_count": rng.integers(0, 6, n),
            "error_code": rng.choice(["NONE", "ERR_TIMEOUT"], n),
            "split": "train",
            "is_anomaly": rng.integers(0, 2, n),
        }
    )


def test_ratio_features_values():
    df = pd.DataFrame(
        {
            "retry_count": [3],
            "payload_size_kb": [40.0],
            "latency_ms": [100.0],
            "session_duration_sec": [82.0],
        }
    )
    out = RatioFeatures().fit_transform(df)
    assert out["payload_per_attempt"].iloc[0] == pytest.approx(10.0)  # 40 / (3 + 1)
    assert out["latency_per_kb"].iloc[0] == pytest.approx(100.0 / 41.0)
    assert out["latency_x_retry"].iloc[0] == pytest.approx(300.0)
    assert out["log_latency"].iloc[0] == pytest.approx(np.log1p(100.0))


def test_target_encoding_is_out_of_fold_so_own_label_does_not_leak():
    df = tiny_frame()
    y = df["is_anomaly"].to_numpy().copy()
    enc = OutOfFoldTargetEncoder(smoothing=1.0, seed=1)
    before = enc.fit_transform(df, y)["account_id_target_enc"].to_numpy()
    y2 = y.copy()
    y2[0] = 1 - y2[0]  # flip the label of row 0 only
    after = OutOfFoldTargetEncoder(smoothing=1.0, seed=1).fit_transform(df, y2)
    # Row 0's own encoding must not move when only its own label changes.
    assert after["account_id_target_enc"].iloc[0] == pytest.approx(before[0])


def test_target_encoding_unseen_account_gets_global_rate():
    df = tiny_frame()
    enc = OutOfFoldTargetEncoder().fit(df, df["is_anomaly"].to_numpy())
    new = df.head(2).assign(account_id="ACT_NEW")
    out = enc.transform(new)
    assert out["account_id_target_enc"].iloc[0] == pytest.approx(df["is_anomaly"].mean())
    assert out["account_id_freq"].iloc[0] == 0.0


def test_cyclical_hours_23_and_0_are_neighbours():
    df = pd.DataFrame(
        {"timestamp": pd.to_datetime(["2026-09-01 23:00", "2026-09-02 00:00", "2026-09-02 12:00"], utc=True)}
    )
    out = CyclicalTime().fit_transform(df)
    near = np.hypot(
        out["hour_sin"].iloc[0] - out["hour_sin"].iloc[1],
        out["hour_cos"].iloc[0] - out["hour_cos"].iloc[1],
    )
    far = np.hypot(
        out["hour_sin"].iloc[0] - out["hour_sin"].iloc[2],
        out["hour_cos"].iloc[0] - out["hour_cos"].iloc[2],
    )
    assert near < 0.3 < far


def test_account_aggregates_learn_from_fit_rows_only():
    train = tiny_frame()
    agg = AccountAggregates().fit(train)
    test = train.head(3).copy()
    test["latency_ms"] = 10_000.0  # extreme new values must not change the learned means
    out = agg.transform(test)
    expected = train.loc[train["account_id"] == test["account_id"].iloc[0], "latency_ms"].mean()
    assert out["acct_mean_latency_ms"].iloc[0] == pytest.approx(expected)
    unseen = agg.transform(test.assign(account_id="ACT_NEW"))
    assert unseen["acct_n_calls"].iloc[0] == 0.0


def test_binned_edges_come_from_training_rows_and_retry_bucket_steps():
    train = tiny_frame()
    binned = BinnedFeatures(n_bins=4).fit(train)
    low = train.head(1).assign(payload_size_kb=-5.0, retry_count=3)
    high = train.head(1).assign(payload_size_kb=9999.0, retry_count=6)
    assert binned.transform(low)["payload_size_kb_bin"].iloc[0] == 0
    assert binned.transform(high)["payload_size_kb_bin"].iloc[0] == 3
    assert binned.transform(low)["retry_bucket"].iloc[0] == 1
    assert binned.transform(high)["retry_bucket"].iloc[0] == 2


def test_feature_builder_drops_ids_target_and_requested_columns():
    df = tiny_frame()
    out = FeatureBuilder(groups=ALL_GROUPS, drop_columns=["error_code"]).fit_transform(
        df, df["is_anomaly"].to_numpy()
    )
    for col in ("transaction_id", "account_id", "timestamp", "split", "is_anomaly", "error_code"):
        assert col not in out.columns
    assert out.shape[0] == len(df)
    assert not out.isna().any().any()


def test_feature_builder_transform_has_same_columns_as_fit():
    df = tiny_frame()
    builder = FeatureBuilder(groups=ALL_GROUPS)
    fitted = builder.fit_transform(df, df["is_anomaly"].to_numpy())
    again = builder.transform(df.head(10))
    assert list(fitted.columns) == list(again.columns)


def test_feature_builder_rejects_unknown_group():
    df = tiny_frame()
    with pytest.raises(ValueError, match="Unknown feature groups"):
        FeatureBuilder(groups=["nope"]).fit_transform(df, df["is_anomaly"].to_numpy())


def test_error_signal_features_are_label_free_for_accounts_and_flag_error_with_retries():
    from src.features import ErrorSignalFeatures

    df = tiny_frame(120)
    df.loc[df.index[:6], "retry_count"] = 4
    df.loc[df.index[:6], "error_code"] = "ERR_TIMEOUT"
    y = df["is_anomaly"].to_numpy()
    feat = ErrorSignalFeatures(seed=1)
    out = feat.fit_transform(df, y)
    assert (out["error_and_retry3"].iloc[:6] == 1.0).all()
    assert out["error_and_retry3"].iloc[6:].sum() == (
        ((df["error_code"] != "NONE") & (df["retry_count"] >= 3)).iloc[6:]).sum()
    # account columns do not change when labels change (they never use labels)
    flipped = ErrorSignalFeatures(seed=1).fit_transform(df, 1 - y)
    assert out["acct_error_rate"].equals(flipped["acct_error_rate"])
    assert out["acct_error_codes_distinct"].equals(flipped["acct_error_codes_distinct"])
    # new rows reuse the fitted medians and rates
    assert list(feat.transform(df.head(5)).columns) == list(out.columns)


def test_feature_builder_accepts_the_extra_group():
    df = tiny_frame()
    out = FeatureBuilder(groups=("error_signal",)).fit_transform(df, df["is_anomaly"].to_numpy())
    assert "error_code_target_enc" in out.columns
