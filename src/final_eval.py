"""Score the held-out test split once and write the test metrics, figures and audit tables.

Run after notebook 04 has saved models/best_model.joblib:  python -m src.final_eval
"""

from __future__ import annotations

import json
import os
import sys
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from src.pipeline import (
    SEED,
    build_pipeline,
    get_baselines,
    get_models,
    load_splits,
    score_probs,
    split_xy,
)

OUT = "reports"
FIG = "reports/figures"
SUBGROUP_COLS = ["client_tier", "region", "channel", "interaction_type"]


def clean_name(name: str) -> str:
    return name.split("__", 1)[-1]


def confusion_dict(y, prob, threshold):
    tn, fp, fn, tp = confusion_matrix(y, (prob >= threshold).astype(int), labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def expected_calibration_error(y, prob, bins: int = 10) -> float:
    """Average gap between predicted and observed rate, weighted by bin size (quantile bins)."""
    edges = np.unique(np.quantile(prob, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # every score is identical: one bin
        return float(abs(prob.mean() - y.mean()))
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, len(edges) - 2)
    total = 0.0
    for b in range(len(edges) - 1):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(prob[mask].mean() - y[mask].mean())
    return float(total)


def method_scores(y, prob) -> dict:
    return {
        "pr_auc": float(average_precision_score(y, prob)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "ece": expected_calibration_error(y, prob),
        "mean_prob": float(prob.mean()),
    }


def baseline_and_classical_metrics(X_train, y_train, X_test, y_test) -> dict:
    out = {}
    for name, est in {**get_baselines(), **get_models()}.items():
        pipe = build_pipeline(est).fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        out[name] = {k: float(v) for k, v in score_probs(y_test, prob).items()}
        out[name].update(confusion_dict(y_test, prob, 0.5))
    return out


def calibration_figure(y, raw, cal, method):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    for prob, label in ((raw, "tuned model, uncalibrated"), (cal, f"after {method} calibration")):
        frac, mean = calibration_curve(y, prob, n_bins=8, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=label)
    top = max(0.5, float(max(raw.max(), cal.max())))
    ax.plot([0, top], [0, top], "k--", label="perfect")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed anomaly rate")
    ax.set_title("Reliability curve on the test split (8 quantile bins)")
    ax.legend()
    axes[1].hist([raw, cal], bins=30, label=["uncalibrated", "calibrated"], log=True)
    axes[1].set_xlabel("predicted probability")
    axes[1].set_ylabel("rows (log scale)")
    axes[1].set_title("Score distribution")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/calibration_curve.png", dpi=130)
    plt.close(fig)


def shap_outputs(bundle, X_test, y_test, cal_prob):
    pipe = bundle.pipeline
    model = pipe.named_steps["clf"]
    feats = pipe.named_steps["features"].transform(X_test)
    matrix = pipe.named_steps["prep"].transform(feats)
    names = [clean_name(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    base = float(np.ravel(explainer.expected_value)[-1])

    plt.figure()
    shap.summary_plot(values, matrix, feature_names=names, show=False, max_display=15)
    plt.title("TreeSHAP beeswarm (test split, log-odds of the raw model)")
    plt.tight_layout()
    plt.savefig(f"{FIG}/shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close()

    importance = pd.Series(np.abs(values).mean(axis=0), index=names).sort_values(ascending=False)
    top = importance.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top.index, top.to_numpy(), color="#3b6ea5")
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    ax.set_title("TreeSHAP mean absolute importance (test split)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/shap_importance_bar.png", dpi=130)
    plt.close(fig)

    pred_pos = cal_prob >= bundle.threshold
    y = np.asarray(y_test)
    picks = {
        "true_positive": np.where((y == 1) & pred_pos)[0],
        "false_positive": np.where((y == 0) & pred_pos)[0],
        "false_negative": np.where((y == 1) & ~pred_pos)[0],
        "true_negative": np.where((y == 0) & ~pred_pos)[0],
    }
    chosen = {}
    for kind, idx in picks.items():
        if len(idx) == 0:
            continue
        pick = idx[np.argmax(cal_prob[idx])] if kind != "true_negative" else idx[len(idx) // 2]
        chosen[kind] = int(pick)
        explanation = shap.Explanation(
            values=values[pick], base_values=base, data=matrix[pick], feature_names=names
        )
        plt.figure()
        shap.plots.waterfall(explanation, max_display=10, show=False)
        plt.title(f"Local explanation: {kind.replace('_', ' ')} (test row {pick})", fontsize=10)
        plt.savefig(f"{FIG}/shap_waterfall_{kind}.png", dpi=130, bbox_inches="tight")
        plt.close()
    return values, names, importance, chosen


def permutation_check(bundle, X_test, y_test, repeats: int = 10) -> pd.DataFrame:
    """Shuffle one raw column at a time in the test rows and measure the PR-AUC drop."""
    rng = np.random.default_rng(SEED)
    base = average_precision_score(y_test, bundle.predict_proba(X_test))
    rows = []
    for col in [c for c in X_test.columns if c not in ("transaction_id", "split")]:
        drops = []
        for _ in range(repeats):
            shuffled = X_test.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            drops.append(base - average_precision_score(y_test, bundle.predict_proba(shuffled)))
        rows.append({"column": col, "pr_auc_drop_mean": np.mean(drops), "pr_auc_drop_std": np.std(drops)})
    return pd.DataFrame(rows).sort_values("pr_auc_drop_mean", ascending=False)


def root_cause(row, kind: str) -> str:
    has_err = row["error_code"] != "NONE"
    many_retry = row["retry_count"] >= 3
    if kind == "FN":
        if not has_err and not many_retry:
            return "no visible warning sign (no error code, fewer than 3 retries): looks like normal traffic"
        if not has_err and many_retry:
            return "3+ retries but no error code: model weighs the error code far more than retries"
        return "has an error code but a quiet profile otherwise: score stayed below the alert level"
    if has_err and many_retry:
        return "error code plus 3+ retries: the strongest warning signs, but this call was labelled normal"
    if has_err:
        return "error code present (22% of such rows are anomalies, so 78% are normal): label noise or context the data lacks"
    if many_retry:
        return "3+ retries without an error code: retry spike that was labelled normal"
    return "unusual payload or latency profile but labelled normal"


def error_audit(bundle, X_test, y_test, cal_prob, values, names) -> pd.DataFrame:
    y = np.asarray(y_test)
    fp_idx = np.where(y == 0)[0]
    fn_idx = np.where(y == 1)[0]
    fp_idx = fp_idx[np.argsort(-cal_prob[fp_idx])][:10]
    fn_idx = fn_idx[np.argsort(cal_prob[fn_idx])][:10]
    rows = []
    for kind, idxs in (("FP", fp_idx), ("FN", fn_idx)):
        for i in idxs:
            r = X_test.iloc[i]
            order = np.argsort(-np.abs(values[i]))[:3]
            drivers = "; ".join(f"{names[j]} ({values[i][j]:+.2f})" for j in order)
            rows.append(
                {
                    "kind": kind,
                    "transaction_id": r["transaction_id"],
                    "predicted_prob": round(float(cal_prob[i]), 4),
                    "true_label": int(y[i]),
                    "error_code": r["error_code"],
                    "retry_count": int(r["retry_count"]),
                    "payload_size_kb": round(float(r["payload_size_kb"]), 2),
                    "latency_ms": round(float(r["latency_ms"]), 1),
                    "client_tier": r["client_tier"],
                    "top_shap_drivers": drivers,
                    "root_cause": root_cause(r, kind),
                }
            )
    return pd.DataFrame(rows)


def subgroup_table(X_test, y_test, cal_prob, threshold) -> pd.DataFrame:
    rows = []
    y = np.asarray(y_test)
    for col in SUBGROUP_COLS:
        for value, idx in X_test.groupby(col).indices.items():
            yy, pp = y[idx], cal_prob[idx]
            pred = pp >= threshold
            pos, neg = int(yy.sum()), int((yy == 0).sum())
            rows.append(
                {
                    "attribute": col,
                    "group": value,
                    "n": len(idx),
                    "positives": pos,
                    "roc_auc": roc_auc_score(yy, pp) if 0 < pos < len(yy) else np.nan,
                    "pr_auc": average_precision_score(yy, pp) if pos else np.nan,
                    "flag_rate": float(pred.mean()),
                    "recall": float(pred[yy == 1].mean()) if pos else np.nan,
                    "false_positive_rate": float(pred[yy == 0].mean()) if neg else np.nan,
                    "precision": float(yy[pred].mean()) if pred.any() else np.nan,
                    "mean_prob": float(pp.mean()),
                    "base_rate": float(yy.mean()),
                }
            )
    return pd.DataFrame(rows)


def main(dry_run: bool = False) -> None:
    """Score the test split once. ``dry_run`` uses the validation split and writes to /tmp/dryrun."""
    global OUT, FIG
    warnings.filterwarnings("ignore")
    if dry_run:
        OUT, FIG = "/tmp/dryrun", "/tmp/dryrun/figures"
    os.makedirs(FIG, exist_ok=True)
    train, val, test_holder = load_splits()
    test = val if dry_run else test_holder.get()  # the ONLY place the test rows are taken out
    X_train, y_train = split_xy(train)
    X_val, y_val = split_xy(val)
    X_test, y_test = split_xy(test)
    y = np.asarray(y_test)

    bundle = joblib.load("models/best_model.joblib")
    raw = bundle.pipeline.predict_proba(X_test)[:, 1]
    cal = bundle.predict_proba(X_test)
    method = bundle.meta.get("calibration_method", "sigmoid")
    # the other method, fitted on validation only, scored on the same test rows
    isotonic = CalibratedClassifierCV(bundle.pipeline, method="isotonic", cv="prefit").fit(X_val, y_val)
    iso = isotonic.predict_proba(X_test)[:, 1]

    result = {"n_test": int(len(y)), "n_positive": int(y.sum())}
    result["models"] = baseline_and_classical_metrics(X_train, y_train, X_test, y_test)
    raw_scores = {k: float(v) for k, v in score_probs(y, raw, 0.5).items()}
    cal_scores = {k: float(v) for k, v in score_probs(y, cal, bundle.threshold).items()}
    result["models"][f"Tuned {bundle.meta['model']} (raw scores, threshold 0.5)"] = {
        **raw_scores,
        **confusion_dict(y, raw, 0.5),
    }
    result["models"][f"Tuned {bundle.meta['model']} (calibrated, max-F1 threshold)"] = {
        **cal_scores,
        **confusion_dict(y, cal, bundle.threshold),
    }
    result["thresholds"] = {}
    for name, t in bundle.thresholds.items():
        if t is None:
            continue
        s = score_probs(y, cal, t)
        result["thresholds"][name] = {
            "threshold": float(t),
            **{k: float(s[k]) for k in ("precision", "recall", "f1")},
            "flagged": int((cal >= t).sum()),
            **confusion_dict(y, cal, t),
        }
    result["calibration"] = {
        "brier_uncalibrated": float(brier_score_loss(y, raw)),
        "brier_calibrated": float(brier_score_loss(y, cal)),
        "ece_uncalibrated": expected_calibration_error(y, raw),
        "ece_calibrated": expected_calibration_error(y, cal),
        "mean_prob_uncalibrated": float(raw.mean()),
        "mean_prob_calibrated": float(cal.mean()),
        "observed_rate": float(y.mean()),
    }
    calibration_figure(y, raw, cal, method)
    result["calibration_methods"] = {
        "uncalibrated": method_scores(y, raw),
        f"{method} (shipped)": method_scores(y, cal),
        "isotonic": method_scores(y, iso),
    }
    # keep the validation rows from notebook 04 and add the test rows
    table = pd.read_csv("reports/calibration_methods.csv")
    table = table[table["split"] == "validation"]
    split = "validation as test (dry run)" if dry_run else "test"
    new = [
        {"split": split, "method": name.split(" ")[0], "fit": "fitted on validation" if name != "uncalibrated" else "none", **scores}
        for name, scores in result["calibration_methods"].items()
    ]
    pd.concat([table, pd.DataFrame(new)]).round(5).to_csv(f"{OUT}/calibration_methods.csv", index=False)

    values, names, importance, chosen = shap_outputs(bundle, X_test, y_test, cal)
    result["shap_top_features"] = {k: float(v) for k, v in importance.head(10).items()}
    result["waterfall_rows"] = chosen
    perm = permutation_check(bundle, X_test, y_test)
    perm.round(5).to_csv(f"{OUT}/permutation_check.csv", index=False)
    audit = error_audit(bundle, X_test, y_test, cal, values, names)
    audit.to_csv(f"{OUT}/error_audit.csv", index=False)
    sub = subgroup_table(X_test, y_test, cal, bundle.threshold)
    sub.round(4).to_csv(f"{OUT}/subgroup_metrics.csv", index=False)

    with open(f"{OUT}/test_metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["thresholds"], indent=2))
    print(importance.head(8))


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
