"""Tests for the saved model and the final-evaluation helpers."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.final_eval import expected_calibration_error, root_cause, subgroup_table

CODE = """
import hashlib, joblib, numpy as np, pandas as pd
from src.pipeline import load_splits, split_xy
digest = hashlib.sha256(open("models/best_model.joblib", "rb").read()).hexdigest()
assert digest == open("models/best_model.sha256").read().split()[0]
bundle = joblib.load("models/best_model.joblib")
_, val, _ = load_splits()
X, _ = split_xy(val.head(300))
p = bundle.predict_proba(X)
assert p.shape == (300,) and np.all((p >= 0) & (p <= 1))
assert set(np.unique(bundle.predict(X))) <= {0, 1}
print("ok")
"""


def fresh_session_env():
    # the current environment, with the repo root first on PYTHONPATH
    old = os.environ.get("PYTHONPATH")
    return {**os.environ, "PYTHONPATH": "." + (os.pathsep + old if old else "")}


def test_fresh_session_env_keeps_the_inherited_environment(monkeypatch):
    monkeypatch.setenv("FRESH_SESSION_MARKER", "kept")
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    env = fresh_session_env()
    assert env["FRESH_SESSION_MARKER"] == "kept"
    assert env["PYTHONPATH"] == "." + os.pathsep + "/somewhere"


def test_fresh_session_env_sets_pythonpath_when_none_is_inherited(monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert fresh_session_env()["PYTHONPATH"] == "."


def test_best_model_reloads_and_predicts_in_a_fresh_python_session():
    run = subprocess.run(
        [sys.executable, "-c", CODE], capture_output=True, text=True, env=fresh_session_env()
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "ok"


def test_saved_model_checksum_matches_the_file():
    expected = Path("models/best_model.sha256").read_text().split()[0]
    assert hashlib.sha256(Path("models/best_model.joblib").read_bytes()).hexdigest() == expected


def test_expected_calibration_error_is_zero_for_a_perfect_constant_forecast():
    y = np.array([0] * 90 + [1] * 10)
    assert expected_calibration_error(y, np.full(100, 0.1)) == pytest.approx(0.0, abs=1e-9)
    assert expected_calibration_error(y, np.full(100, 0.6)) == pytest.approx(0.5, abs=1e-9)


def test_root_cause_separates_quiet_false_negatives_from_noisy_false_positives():
    quiet = pd.Series({"error_code": "NONE", "retry_count": 0})
    loud = pd.Series({"error_code": "ERR_TIMEOUT", "retry_count": 4})
    assert "no visible warning sign" in root_cause(quiet, "FN")
    assert "strongest warning signs" in root_cause(loud, "FP")


def test_subgroup_table_counts_and_rates():
    X = pd.DataFrame(
        {
            "client_tier": ["a", "a", "b", "b"],
            "region": ["r"] * 4,
            "channel": ["c"] * 4,
            "interaction_type": ["t"] * 4,
        }
    )
    table = subgroup_table(X, np.array([1, 0, 1, 0]), np.array([0.9, 0.1, 0.2, 0.1]), 0.5)
    tier = table[table["attribute"] == "client_tier"].set_index("group")
    assert tier.loc["a", "recall"] == 1.0
    assert tier.loc["b", "recall"] == 0.0
    assert tier["n"].sum() == 4
