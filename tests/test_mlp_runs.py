"""Tests for src/mlp_runs.py on a tiny synthetic set (no real data, no MLflow)."""

import torch

from src.mlp_runs import BASE, RUNS, run


def tiny_data():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 5, generator=g)
    y = (x[:, 0] > 0).long()
    return x[:150], y[:150], x[150:], y[150:]


def test_same_config_gives_the_same_numbers():
    config = {**BASE, "max_epochs": 5, "hidden": 8}
    assert run(config, tiny_data())[0] == run(config, tiny_data())[0]


def test_early_stopping_stops_before_the_epoch_limit_and_keeps_the_best_epoch():
    config = {**BASE, "max_epochs": 200, "patience": 3, "lr": 0.05, "hidden": 8}
    row, curve = run(config, tiny_data())
    assert row["epochs_run"] < 200
    assert row["val_loss_best"] == min(c["val_loss"] for c in curve)
    assert row["epochs_run"] - row["best_epoch"] == 3


def test_six_runs_cover_the_planned_changes():
    assert len(RUNS) == 6
    assert {c.get("dropout") for c in RUNS.values()} >= {None, 0.5}
    assert any(c.get("patience") == 5 for c in RUNS.values())
