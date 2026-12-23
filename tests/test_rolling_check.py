"""Tests for src/rolling_check.py: every history value must come from strictly earlier rows."""

import numpy as np
import pandas as pd
import pytest

from src.rolling_check import HISTORY, account_features, add_features, check_signals

MINUTES = [0, 10, 30, 70, 130, 135, 140]


def one_account(account="A"):
    start = pd.Timestamp("2026-09-01", tz="UTC")
    return pd.DataFrame(
        {
            "account_id": account,
            "timestamp": [start + pd.Timedelta(minutes=m) for m in MINUTES],
            "retry_count": [0, 1, 2, 3, 4, 5, 6],
            "latency_ms": [10.0, 20, 30, 40, 50, 60, 70],
            "payload_size_kb": [1.0, 2, 3, 4, 5, 6, 7],
        }
    )


def test_history_values_on_a_small_account():
    out = add_features(one_account()).reset_index(drop=True)
    assert np.isnan(out["retry_mean_prev5"][0])  # the first call has no past
    assert out["retry_mean_prev5"][1:].tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]  # last: rows 1 to 5
    assert out["latency_prev10_median"][6] == 35.0  # median of 10 to 60
    assert out["calls_prev60min"].tolist() == [0, 1, 2, 2, 1, 1, 2]  # a call exactly 60 min back counts
    assert out["latency_vs_prev10"][6] == 70.0 / 35.0


@pytest.mark.parametrize("k", [2, 3, 5])
def test_a_row_never_reads_its_own_value_or_a_later_one(k):
    base = add_features(one_account()).reset_index(drop=True)
    changed = one_account()
    changed.loc[k, ["retry_count", "latency_ms", "payload_size_kb"]] = [99, 9999.0, 9999.0]  # row k only
    after_own = add_features(changed).reset_index(drop=True)
    # row k's own history ignores its own new values
    assert after_own.loc[k, HISTORY].tolist() == base.loc[k, HISTORY].tolist()
    # rows before k cannot see row k or anything after it
    assert after_own.loc[: k - 1, HISTORY].equals(base.loc[: k - 1, HISTORY])
    # the change does reach the next row, so the check above is not vacuous
    assert after_own.loc[k + 1, "retry_mean_prev5"] != base.loc[k + 1, "retry_mean_prev5"]


def test_other_accounts_and_row_order_do_not_matter():
    a, b = one_account("A"), one_account("B")
    b["latency_ms"] = 5.0
    both = pd.concat([a, b], ignore_index=True).sample(frac=1, random_state=0)  # shuffled, two accounts
    alone = add_features(a).set_index("timestamp")
    mixed = add_features(both)
    mixed = mixed[mixed["account_id"] == "A"].set_index("timestamp")
    assert mixed.loc[alone.index, HISTORY].equals(alone[HISTORY])


def test_a_repeated_index_is_rejected():
    with pytest.raises(ValueError, match="index must be unique"):
        add_features(pd.concat([one_account("A"), one_account("B")]))


def test_two_calls_at_the_same_time_are_rejected():
    rows = one_account()
    rows.loc[1, "timestamp"] = rows.loc[0, "timestamp"]
    with pytest.raises(ValueError, match="strictly increasing"):
        account_features(rows)


def test_check_signals_counts_flags_and_misses():
    def rows(error, label, retry_mean):
        return pd.DataFrame(
            {
                "error_code": error,
                "is_anomaly": label,
                "retry_mean_prev5": retry_mean,
                "latency_vs_prev10": 1.0,
                "calls_prev60min": 0.0,
                "payload_vs_prev10": 1.0,
            }
        )

    val = rows("NONE", [0] * 20, np.arange(20) / 19)  # the 95th percentile of the signal is 0.95
    test = pd.concat([rows("NONE", [1, 1, 0, 0], [0.99, 0.1, 0.99, 0.2]), rows("ERR", [1], [0.99])], ignore_index=True)
    missed = pd.Series([True, True, False, False, False], index=test.index)
    table = check_signals(val, test, missed).set_index("signal")
    row = table.loc["retry_mean_prev5"]
    assert (row["no_error_anomalies"], row["anomalies_flagged"]) == (2, 1)  # the error row is left out
    assert (row["no_error_normal"], row["normal_flagged"]) == (2, 1)
    assert (row["model_misses"], row["model_misses_flagged"]) == (2, 1)
    assert table.loc["any of the four", "anomalies_flagged"] == 1
