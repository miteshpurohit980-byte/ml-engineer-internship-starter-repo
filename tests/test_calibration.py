"""Isotonic calibration as notebook 04 does it: a fitted model, calibrated on rows it never saw."""

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

# cv="prefit" is deprecated in scikit-learn 1.6 and removed in 1.8
pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def make_rows(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    p = 1 / (1 + np.exp(-(x[:, 0] + 0.5 * x[:, 1] - 2.5)))  # about 10% positives
    y = (rng.random(n) < p).astype(int)
    return x, y


@pytest.fixture(scope="module")
def fitted():
    x_train, y_train = make_rows(1000, seed=0)
    x_val, y_val = make_rows(600, seed=1)
    model = LogisticRegression(class_weight={0: 1, 1: 10}).fit(x_train, y_train)  # inflates scores
    calibrated = CalibratedClassifierCV(model, method="isotonic", cv="prefit").fit(x_val, y_val)
    return model, calibrated, x_val, y_val


def test_calibrated_mean_matches_the_base_rate(fitted):
    model, calibrated, x_val, y_val = fitted
    raw = model.predict_proba(x_val)[:, 1]
    cal = calibrated.predict_proba(x_val)[:, 1]
    assert abs(raw.mean() - y_val.mean()) > 0.02  # the raw scores really are off
    assert abs(cal.mean() - y_val.mean()) < 0.02


def test_calibration_never_inverts_the_ordering(fitted):
    model, calibrated, _, _ = fitted
    x_new, _ = make_rows(500, seed=2)
    raw = model.predict_proba(x_new)[:, 1]
    cal = calibrated.predict_proba(x_new)[:, 1]
    order = np.argsort(raw)
    assert (np.diff(cal[order]) >= 0).all()  # ties are allowed, swaps are not
