"""Do past-only rolling views of each account catch the anomalies that carry no error_code?"""

import sys

import joblib
import numpy as np
import pandas as pd

from src.pipeline import load_modelling_frame, split_xy

HISTORY = ["retry_mean_prev5", "latency_prev10_median", "calls_prev60min", "payload_prev10_median"]
SIGNALS = ["retry_mean_prev5", "latency_vs_prev10", "calls_prev60min", "payload_vs_prev10"]
CUT_QUANTILE = 0.95  # cut = 95th percentile of the signal over normal no-error validation rows


def account_features(rows):
    """Features for one account. Every history value comes from strictly earlier rows."""
    times = rows["timestamp"]
    if not times.is_monotonic_increasing or times.duplicated().any():
        raise ValueError("rows must be in strictly increasing time order within an account")
    before = rows.shift(1)  # row t now holds the values of row t-1, so row t never reads itself
    out = pd.DataFrame(index=rows.index)
    out["retry_mean_prev5"] = before["retry_count"].rolling(5, min_periods=1).mean()
    out["latency_prev10_median"] = before["latency_ms"].rolling(10, min_periods=1).median()
    # closed="left" leaves the current row out; a call exactly 60 minutes earlier counts
    calls = rows.set_index("timestamp")["retry_count"].rolling("60min", closed="left").count()
    out["calls_prev60min"] = calls.fillna(0).to_numpy()  # the first call has no earlier calls
    out["payload_prev10_median"] = before["payload_size_kb"].rolling(10, min_periods=1).median()
    # the current call is compared with its own account's past, so it is the numerator here
    out["latency_vs_prev10"] = rows["latency_ms"] / out["latency_prev10_median"]
    out["payload_vs_prev10"] = rows["payload_size_kb"] / out["payload_prev10_median"]
    return out


def add_features(frame):
    """Sort by account and time, build the rolling features and return them next to the frame."""
    if not frame.index.is_unique:
        raise ValueError("the frame index must be unique, the features are joined back on it")
    frame = frame.sort_values(["account_id", "timestamp"])
    parts = [account_features(rows) for _, rows in frame.groupby("account_id")]
    return frame.join(pd.concat(parts))


def check_signals(val, test, missed):
    """Flag counts per signal on the no-error rows of test, with cuts taken from validation."""
    val = val[val["error_code"] == "NONE"]
    test = test[test["error_code"] == "NONE"]
    cuts = val[val["is_anomaly"] == 0][SIGNALS].quantile(CUT_QUANTILE)
    anomalies = test["is_anomaly"] == 1
    normal = test["is_anomaly"] == 0
    flags = pd.DataFrame({s: test[s] > cuts[s] for s in SIGNALS})  # NaN (no history) is not flagged
    flags["any of the four"] = flags.any(axis=1)
    rows = []
    for name in flags.columns:
        flag = flags[name]
        rows.append(
            {
                "signal": name,
                "cut": cuts.get(name, np.nan),
                "no_error_anomalies": int(anomalies.sum()),
                "anomalies_flagged": int((flag & anomalies).sum()),
                "no_error_normal": int(normal.sum()),
                "normal_flagged": int((flag & normal).sum()),
                "false_positive_rate": float((flag & normal).sum() / normal.sum()),
                "model_misses": int(missed.loc[test.index].sum()),
                "model_misses_flagged": int((flag & missed.loc[test.index]).sum()),
            }
        )
    return pd.DataFrame(rows)


def main(dry_run=False, out_path="reports/rolling_feature_check.csv"):
    base = load_modelling_frame()
    full = add_features(base)  # history is every earlier row of the account, no labels are used
    val = full[full["split"] == "val"]
    test = full[full["split"] == ("val" if dry_run else "test")]  # dry run: validation stands in for test

    bundle = joblib.load("models/best_model.joblib")
    x_test, y_test = split_xy(base.loc[test.index])
    prob = pd.Series(bundle.predict_proba(x_test), index=test.index)
    missed = (test["is_anomaly"] == 1) & (prob < bundle.threshold)

    table = check_signals(val, test, missed)
    table.round(4).to_csv(out_path, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    if "--dry-run" in sys.argv:
        main(dry_run=True, out_path="/tmp/dryrun/rolling_feature_check.csv")
    else:
        main()
