"""Five engineered feature groups for the anomaly model (Week 2, Task 2.2).

Every group is a small scikit-learn transformer that takes a DataFrame and returns a
DataFrame. Anything that learns a number from data (target means, account averages,
bin edges) learns it in ``fit`` from the training rows it is given. Inside a Pipeline
that means the training folds only, never the validation fold or the test split.

Groups, with the reason for each:

1. ``ratio``   payload per attempt, latency per kB, duration per kB, log latency.
   Retries and big payloads together look like a bot or a failing client, and a ratio
   says that in one number. Log1p tames the long tail left after capping.
2. ``target_enc``  out-of-fold smoothed target encoding plus frequency encoding of
   ``account_id`` (1,501 values, too many for one-hot). Each training row is encoded
   with a mean learned from the other folds only, so its own label never leaks in.
3. ``cyclical``  sine and cosine of hour of day and day of week. Hour 23 and hour 0 are
   neighbours, but as plain numbers they are 23 apart. The data covers only
   September 2026, so month is constant and is left out on purpose.
4. ``group_agg``  per-account averages (latency, payload, retries, number of calls),
   learned from the training rows, and how far this call is from its account's usual.
   A call that is unusual for its own account is a classic anomaly signal.
5. ``binned``  quantile bins of payload, latency and session length (edges from the
   training rows) and a ``retry_bucket`` (0-2, 3, 4+). Week 1 EDA (figure 5, train
   split) showed the anomaly rate jumping at 3 retries, which is a step, not a line.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold

ALL_GROUPS = ("ratio", "target_enc", "cyclical", "group_agg", "binned")
EXTRA_GROUPS = ("error_signal",)

# Columns that identify a row or the split. They never go into the model as they are.
ID_COLS = ["transaction_id", "account_id", "timestamp", "split"]
TARGET = "is_anomaly"


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Group 1: ratio, interaction and log features. Stateless, so nothing is learned."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        attempts = X["retry_count"].astype(float) + 1.0
        out["payload_per_attempt"] = X["payload_size_kb"] / attempts
        out["latency_per_kb"] = X["latency_ms"] / (X["payload_size_kb"] + 1.0)
        out["duration_per_kb"] = X["session_duration_sec"] / (X["payload_size_kb"] + 1.0)
        out["latency_x_retry"] = X["latency_ms"] * X["retry_count"].astype(float)
        out["log_latency"] = np.log1p(X["latency_ms"])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(
            [
                "payload_per_attempt",
                "latency_per_kb",
                "duration_per_kb",
                "latency_x_retry",
                "log_latency",
            ]
        )


class OutOfFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Group 2: smoothed target encoding and frequency encoding with out-of-fold fitting.

    ``fit_transform`` (used on training rows) encodes each row with a mean learned from
    the other ``n_splits - 1`` folds, so a row's own label is never used for its own
    value. ``transform`` (used on new rows) uses the mean learned from all training rows.
    Unseen categories get the global rate. ``smoothing`` pulls small groups to the
    global rate: enc = (sum + m * global) / (n + m).
    """

    def __init__(self, column="account_id", n_splits=5, smoothing=20.0, seed=42):
        self.column = column
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.seed = seed

    def _stats(self, keys, y):
        frame = pd.DataFrame({"k": keys.to_numpy(), "y": np.asarray(y, dtype=float)})
        return frame.groupby("k")["y"].agg(["sum", "count"])

    def _encode(self, keys, grouped, prior):
        s = keys.map(grouped["sum"]).astype(float).fillna(0.0)
        n = keys.map(grouped["count"]).astype(float).fillna(0.0)
        return (s + self.smoothing * prior) / (n + self.smoothing), n

    def fit(self, X, y=None):
        y = np.asarray(y, dtype=float)
        self.prior_ = float(y.mean())
        self.stats_ = self._stats(X[self.column], y)
        self.freq_ = X[self.column].value_counts()
        self.n_train_ = len(X)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        y = np.asarray(y, dtype=float)
        keys = X[self.column].reset_index(drop=True)
        enc = np.full(len(X), self.prior_)
        kf = KFold(self.n_splits, shuffle=True, random_state=self.seed)
        for fit_idx, enc_idx in kf.split(keys):
            grouped = self._stats(keys.iloc[fit_idx], y[fit_idx])
            prior = float(y[fit_idx].mean())
            enc[enc_idx], _ = self._encode(keys.iloc[enc_idx], grouped, prior)
        out = pd.DataFrame(index=X.index)
        out[f"{self.column}_target_enc"] = enc
        out[f"{self.column}_freq"] = X[self.column].map(self.freq_).to_numpy() / self.n_train_
        return out

    def transform(self, X):
        enc, _ = self._encode(X[self.column], self.stats_, self.prior_)
        out = pd.DataFrame(index=X.index)
        out[f"{self.column}_target_enc"] = enc.to_numpy()
        freq = X[self.column].map(self.freq_).fillna(0.0)
        out[f"{self.column}_freq"] = freq.to_numpy() / self.n_train_
        return out


class CyclicalTime(BaseEstimator, TransformerMixin):
    """Group 3: sine and cosine of hour of day and day of week. Stateless."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        ts = pd.to_datetime(X["timestamp"], utc=True)
        out = pd.DataFrame(index=X.index)
        hour = ts.dt.hour + ts.dt.minute / 60.0
        dow = ts.dt.dayofweek.astype(float)
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        return out


class AccountAggregates(BaseEstimator, TransformerMixin):
    """Group 4: per-account averages learned from training rows, and deviation from them.

    Uses only the numeric columns, never the label. Accounts not seen in training fall
    back to the global mean. The training rows' own values are inside their account
    mean (a mild self-inclusion). With about 17 rows per account this is small, and the
    ablation checks the group under account-grouped CV as well.
    """

    COLS = ("latency_ms", "payload_size_kb", "retry_count")

    def fit(self, X, y=None):
        data = X[list(self.COLS)].astype(float)
        data["account_id"] = X["account_id"].to_numpy()
        self.means_ = data.groupby("account_id")[list(self.COLS)].mean()
        self.counts_ = data.groupby("account_id").size()
        self.global_ = data[list(self.COLS)].mean()
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        keys = X["account_id"]
        for col in self.COLS:
            mean = keys.map(self.means_[col]).astype(float).fillna(self.global_[col])
            out[f"acct_mean_{col}"] = mean.to_numpy()
            out[f"{col}_minus_acct_mean"] = X[col].astype(float).to_numpy() - mean.to_numpy()
        out["acct_n_calls"] = keys.map(self.counts_).astype(float).fillna(0.0).to_numpy()
        return out


class BinnedFeatures(BaseEstimator, TransformerMixin):
    """Group 5: quantile bins (edges from training rows) and a retry bucket."""

    COLS = ("payload_size_kb", "latency_ms", "session_duration_sec")

    def __init__(self, n_bins=5):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = {c: np.unique(np.nanquantile(X[c].astype(float), qs)) for c in self.COLS}
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        for col in self.COLS:
            values = X[col].astype(float)
            bins = np.searchsorted(self.edges_[col], values.to_numpy()).astype(float)
            out[f"{col}_bin"] = np.where(values.isna(), np.nan, bins)  # gaps stay gaps
        retries = X["retry_count"].astype(int)
        out["retry_bucket"] = np.select([retries <= 2, retries == 3], [0.0, 1.0], default=2.0)
        return out


class ErrorSignalFeatures(BaseEstimator, TransformerMixin):
    """Extra group 6: features built on ``error_code``, the column that carries the signal.

    * out-of-fold smoothed anomaly rate per error code and its frequency
    * session duration minus the median duration of the same error code (medians learned
      from the fit rows; a missing duration stays missing)
    * per account: number of distinct error codes seen and share of calls with an error
      (learned from the fit rows, labels never used)
    * ``error_and_retry3``: an error code together with 3 or more retries (Week 1 figure 8)
    """

    def __init__(self, seed=42):
        self.seed = seed

    def _build(self, X, enc):
        out = enc.copy()
        has_err = X["error_code"] != "NONE"
        med = X["error_code"].map(self.code_median_).astype(float)
        out["duration_minus_code_median"] = X["session_duration_sec"].astype(float) - med
        out["acct_error_codes_distinct"] = (
            X["account_id"].map(self.acct_distinct_).astype(float).fillna(0.0)
        )
        out["acct_error_rate"] = (
            X["account_id"].map(self.acct_rate_).astype(float).fillna(self.global_rate_)
        )
        out["error_and_retry3"] = (has_err & (X["retry_count"] >= 3)).astype(float)
        return out

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.enc_ = OutOfFoldTargetEncoder(column="error_code", seed=self.seed)
        enc = self.enc_.fit_transform(X, y)
        self.code_median_ = X.groupby("error_code")["session_duration_sec"].median()
        has_err = X["error_code"] != "NONE"
        frame = pd.DataFrame({"a": X["account_id"].to_numpy(), "e": has_err.to_numpy()})
        self.acct_rate_ = frame.groupby("a")["e"].mean()
        self.global_rate_ = float(has_err.mean())
        codes = X.loc[has_err, ["account_id", "error_code"]]
        self.acct_distinct_ = codes.groupby("account_id")["error_code"].nunique()
        return self._build(X, enc)

    def transform(self, X):
        return self._build(X, self.enc_.transform(X))


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Keep the raw model columns and add the chosen feature groups.

    Args:
        groups: names from ``ALL_GROUPS`` to add. An empty list gives the raw columns.
        drop_columns: raw columns to leave out, for example ``["error_code"]``.
        seed: seed for the out-of-fold split in the target encoder.

    The ID columns (transaction_id, account_id, timestamp, split) and the target are
    always removed from the output, so the model only sees real predictors.
    """

    def __init__(self, groups=(), drop_columns=(), seed=42):
        self.groups = groups
        self.drop_columns = drop_columns
        self.seed = seed

    def _parts(self):
        makers = {
            "ratio": lambda: RatioFeatures(),
            "target_enc": lambda: OutOfFoldTargetEncoder(seed=self.seed),
            "cyclical": lambda: CyclicalTime(),
            "group_agg": lambda: AccountAggregates(),
            "binned": lambda: BinnedFeatures(),
            "error_signal": lambda: ErrorSignalFeatures(seed=self.seed),
        }
        unknown = set(self.groups) - set(makers)
        if unknown:
            raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
        return [(g, makers[g]()) for g in self.groups]

    def _base(self, X):
        drop = set(ID_COLS) | {TARGET} | set(self.drop_columns)
        return X[[c for c in X.columns if c not in drop]]

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.parts_ = self._parts()
        pieces = [self._base(X)]
        for _, part in self.parts_:
            pieces.append(part.fit_transform(X, y))
        out = pd.concat(pieces, axis=1)
        self.columns_ = list(out.columns)
        return out

    def transform(self, X):
        pieces = [self._base(X)] + [part.transform(X) for _, part in self.parts_]
        return pd.concat(pieces, axis=1)[self.columns_]
