"""Clean the telemetry data and save it as one Parquet file.

Run from the repository root:
    python src/cleaning.py --input data/raw/attenomy_telemetry_raw.csv --output data/clean/clean.parquet
"""

import argparse
import os
import sys

import pandas as pd

# lets "python src/cleaning.py" find the src package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_data, train_val_test_split  # noqa: E402

NUMBER_COLS = ["latency_ms", "payload_size_kb", "session_duration_sec"]
TEXT_COLS = ["interaction_type", "channel", "error_code", "client_tier", "region"]


def drop_bad_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose transaction_id is missing, badly formed or repeated.

    Examples:
        >>> df = pd.DataFrame({"transaction_id": ["TRX_000001", "TRX_000001", "oops", None]})
        >>> drop_bad_ids(df)["transaction_id"].tolist()
        ['TRX_000001']
    """
    ids = df["transaction_id"].astype("string").str.strip()
    is_good = ids.str.fullmatch(r"TRX_\d{6}").fillna(False).astype(bool)
    df = df[is_good].copy()
    df["transaction_id"] = ids[is_good]
    # keep the first row of a repeated id
    return df.drop_duplicates(subset="transaction_id", keep="first")


def parse_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Turn timestamp into a UTC datetime and drop rows that cannot be parsed.

    Examples:
        >>> df = pd.DataFrame({"timestamp": ["2026-09-01T00:00:00Z", "garbage"]})
        >>> len(parse_timestamp(df))
        1
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    return df[df["timestamp"].notna()]


def clean_channel(df: pd.DataFrame) -> pd.DataFrame:
    """Make channel lowercase with underscores, so WEB_APP and web_app match.

    Examples:
        >>> df = pd.DataFrame({"channel": ["WEB_APP", " Python_SDK ", "web app"]})
        >>> clean_channel(df)["channel"].tolist()
        ['web_app', 'python_sdk', 'web_app']
    """
    df = df.copy()
    channel = df["channel"].str.strip().str.lower()
    df["channel"] = channel.str.replace(" ", "_").str.replace("-", "_")
    return df


def fill_missing_text(df: pd.DataFrame) -> pd.DataFrame:
    """Replace blank or missing text values with UNKNOWN (NONE for error_code).

    Examples:
        >>> df = pd.DataFrame({col: [None, " "] for col in TEXT_COLS})
        >>> filled = fill_missing_text(df)
        >>> filled["client_tier"].tolist(), filled["error_code"].tolist()
        (['UNKNOWN', 'UNKNOWN'], ['NONE', 'NONE'])
    """
    df = df.copy()
    for col in TEXT_COLS:
        text = df[col].astype("string").str.strip()
        text = text.replace("", pd.NA)
        # a blank error_code means no error
        if col == "error_code":
            df[col] = text.fillna("NONE")
        else:
            df[col] = text.fillna("UNKNOWN")
    return df


def remove_negative_durations(df: pd.DataFrame) -> pd.DataFrame:
    """Set impossible negative session durations to missing (NaN).

    Examples:
        >>> df = pd.DataFrame({"session_duration_sec": [5.0, -3.0]})
        >>> remove_negative_durations(df)["session_duration_sec"].isna().tolist()
        [False, True]
    """
    df = df.copy()
    is_negative = df["session_duration_sec"] < 0
    df["session_duration_sec"] = df["session_duration_sec"].mask(is_negative)
    return df


def clean_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Run all the row fixes that do not need any learned numbers."""
    df = drop_bad_ids(df)
    df = parse_timestamp(df)
    df = clean_channel(df)
    df = fill_missing_text(df)
    return remove_negative_durations(df)


def fit_stats(train_df: pd.DataFrame, columns: list[str]) -> dict:
    """Learn the median and the IQR outlier limits of each column from train_df.

    Examples:
        >>> train_df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, None]})
        >>> fit_stats(train_df, ["x"])["x"]
        {'median': 2.5, 'low': -0.5, 'high': 5.5}
    """
    stats = {}
    for col in columns:
        values = train_df[col].dropna()
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        stats[col] = {
            "median": float(values.median()),
            "low": float(q1 - 1.5 * iqr),
            "high": float(q3 + 1.5 * iqr),
        }
    return stats


def apply_stats(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Fill gaps with the train median and cap outliers at the train limits.

    Adds a column <name>_was_capped (1 if the value was capped, else 0).

    Examples:
        >>> stats = {"x": {"median": 2.0, "low": 0.0, "high": 5.0}}
        >>> out = apply_stats(pd.DataFrame({"x": [1.0, None, 99.0]}), stats)
        >>> out["x"].tolist(), out["x_was_capped"].tolist()
        ([1.0, 2.0, 5.0], [0, 0, 1])
    """
    df = df.copy()
    for col in stats:
        low = stats[col]["low"]
        high = stats[col]["high"]
        df[col] = df[col].fillna(stats[col]["median"])
        df[col + "_was_capped"] = ((df[col] < low) | (df[col] > high)).astype("int8")
        df[col] = df[col].clip(low, high)
    return df


def set_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Use small dtypes: category for text labels, int8 for flags and counts."""
    df = df.copy()
    for col in TEXT_COLS + ["split"]:
        df[col] = df[col].astype("category")
    flag_cols = [col + "_was_capped" for col in NUMBER_COLS]
    for col in flag_cols + ["retry_count", "is_anomaly"]:
        df[col] = df[col].astype("int8")
    return df


def clean_telemetry_pipeline(input_path: str, output_path: str) -> pd.DataFrame:
    """Load, clean, split, impute, cap and save the telemetry data.

    Returns:
        The cleaned DataFrame that was saved (it has a "split" column).
    """
    needed = ["transaction_id", "timestamp", "retry_count", "is_anomaly"] + NUMBER_COLS + TEXT_COLS
    raw_df = load_data(input_path, required_columns=needed)
    print(f"Rows read: {len(raw_df):,}")
    print(f"Negative durations set to NaN: {(raw_df['session_duration_sec'] < 0).sum()}")

    clean_df = clean_rows(raw_df)
    print(f"Rows kept after cleaning: {len(clean_df):,}")

    # split first, then learn the medians and limits from train_df only
    train_df, val_df, test_df = train_val_test_split(clean_df, (0.70, 0.15, 0.15), 42, "is_anomaly")
    stats = fit_stats(train_df, NUMBER_COLS)
    for col in NUMBER_COLS:
        print(f"{col}: median={stats[col]['median']:.2f} limits={stats[col]['low']:.2f}..{stats[col]['high']:.2f}")

    train_df = apply_stats(train_df, stats)
    val_df = apply_stats(val_df, stats)
    test_df = apply_stats(test_df, stats)
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    final_df = pd.concat([train_df, val_df, test_df]).sort_index().reset_index(drop=True)
    final_df = set_dtypes(final_df)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    final_df.to_parquet(output_path, compression="snappy", index=False)
    print(f"Saved {len(final_df):,} rows to {output_path}")
    print(final_df["split"].value_counts().to_dict())
    return final_df


def main() -> None:
    """Read the command-line options and run the pipeline."""
    parser = argparse.ArgumentParser(description="Clean the Attenomy telemetry data")
    parser.add_argument("--input", default="data/raw/attenomy_telemetry_raw.csv")
    parser.add_argument("--output", default="data/clean/clean.parquet")
    args = parser.parse_args()
    clean_telemetry_pipeline(args.input, args.output)


if __name__ == "__main__":
    main()
