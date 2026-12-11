"""Sweep the alert threshold on the validation split and write reports/threshold_sensitivity.csv."""

import joblib
import numpy as np
import pandas as pd

from src.pipeline import load_splits, split_xy

NOTES = {
    "max_f1": "max-F1 cut",
    "precision_at_least_0.5": "precision >= 0.5 cut",
    "top_5_percent_alert_budget": "5% budget cut",
}


def sweep(y, prob, thresholds):
    """Flagged rows, precision, recall, F1 and reviews per catch at each threshold."""
    rows = []
    for t in thresholds:
        flagged_rows = prob >= t
        flagged = int(flagged_rows.sum())
        caught = int((flagged_rows & (y == 1)).sum())
        precision = caught / flagged if flagged else np.nan
        recall = caught / y.sum()
        rows.append(
            {
                "threshold": round(t, 4),
                "flagged": flagged,
                "precision": precision,
                "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if caught else 0.0,
                "reviews_per_catch": flagged / caught if caught else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("threshold")


def main(out_path="reports/threshold_sensitivity.csv"):
    bundle = joblib.load("models/best_model.joblib")
    _, val, _ = load_splits()  # only the val frame is used; test is not scored here
    x_val, y_val = split_xy(val)
    prob = bundle.predict_proba(x_val)

    grid = {round(t, 4): t for t in np.arange(0.05, 0.6001, 0.01)}
    notes = {}
    for name, t in bundle.thresholds.items():
        grid[round(t, 4)] = t  # keep the exact chosen cut in the grid
        notes[round(t, 4)] = NOTES[name]

    table = sweep(y_val, prob, grid.values())
    table["note"] = table["threshold"].map(notes).fillna("")
    table.round(4).to_csv(out_path, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
