"""Six tracked MLP runs on the tabular features. Train and validation splits only, the test split is never opened."""

import os
import warnings

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

from src.pipeline import SEED, build_pipeline, load_splits, split_xy

BASE = {"hidden": 64, "dropout": 0.2, "lr": 1e-3, "batch_size": 256, "max_epochs": 40, "patience": None, "weight_decay": 0.01, "seed": SEED}
# each run changes one thing from the first run (run 6 changes two: dropout and patience)
RUNS = {
    "run1_base": {},
    "run2_dropout_0.5": {"dropout": 0.5},
    "run3_lr_0.01": {"lr": 1e-2},
    "run4_batch_64": {"batch_size": 64},
    "run5_early_stop": {"patience": 5},
    "run6_dropout_0.5_early_stop": {"dropout": 0.5, "patience": 5},
}


def prepare():
    """Features from the repo pipeline (binned group, fitted on train only) as float32 tensors."""
    train, val, _test_not_opened = load_splits()
    x_tr, y_tr = split_xy(train)
    x_va, y_va = split_xy(val)
    prep = build_pipeline("passthrough", ("binned",), (), SEED).fit(x_tr, y_tr)[:-1]
    x_tr, x_va = (torch.tensor(prep.transform(x), dtype=torch.float32) for x in (x_tr, x_va))
    return x_tr, torch.tensor(y_tr), x_va, torch.tensor(y_va)


class MLP(nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x)


def evaluate(model, x, y, loss_fn):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[:, 1].numpy()
        return loss_fn(logits, y).item(), prob


def run(config, data):
    """Train one config. Returns the summary row and the per-epoch losses."""
    x_tr, y_tr, x_va, y_va = data
    torch.manual_seed(config["seed"])
    model = MLP(x_tr.shape[1], config["hidden"], config["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()
    shuffler = torch.Generator().manual_seed(config["seed"])
    curve, best, best_state, waited = [], (np.inf, 0), None, 0
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(y_tr), generator=shuffler)
        for i in range(0, len(order), config["batch_size"]):
            idx = order[i : i + config["batch_size"]]
            opt.zero_grad()
            loss_fn(model(x_tr[idx]), y_tr[idx]).backward()
            opt.step()
        train_loss = evaluate(model, x_tr, y_tr, loss_fn)[0]  # train loss with dropout off, so it is comparable
        val_loss, _ = evaluate(model, x_va, y_va, loss_fn)
        curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best[0]:
            best, waited = (val_loss, epoch), 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if config["patience"] and waited >= config["patience"]:
            break
    if config["patience"]:
        model.load_state_dict(best_state)  # early stopping keeps the best epoch
    val_loss, prob = evaluate(model, x_va, y_va, loss_fn)
    y = y_va.numpy()
    row = {
        **config,
        "epochs_run": len(curve),
        "best_epoch": best[1],
        "train_loss_last": curve[-1]["train_loss"],
        "val_loss_last": curve[-1]["val_loss"],
        "val_loss_best": best[0],
        "val_pr_auc": average_precision_score(y, prob),
        "val_roc_auc": roc_auc_score(y, prob),
        "val_brier": brier_score_loss(y, prob),
    }
    return row, curve


def main():
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)  # one thread keeps the numbers repeatable
    data = prepare()
    mlflow.set_tracking_uri("sqlite:///mlruns.db")  # mlflow 3 refuses the plain file store, so a local sqlite file
    mlflow.set_experiment("week3_mlp")
    rows, curves = [], []
    for name, change in RUNS.items():
        config = {**BASE, **change}
        row, curve = run(config, data)
        with mlflow.start_run(run_name=name):
            mlflow.log_params(config)
            mlflow.log_metrics({k: v for k, v in row.items() if k.startswith("val_")})
            for c in curve:
                mlflow.log_metrics({"train_loss": c["train_loss"], "val_loss": c["val_loss"]}, step=c["epoch"])
        rows.append({"run": name, **row})
        curves += [{"run": name, **c} for c in curve]
        print(name, {k: round(v, 4) for k, v in row.items() if k.startswith("val_") or k == "best_epoch" or k == "epochs_run"})
    os.makedirs("reports", exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv("reports/week3_mlp_runs.csv", index=False)
    pd.DataFrame(curves).round(5).to_csv("reports/week3_mlp_curves.csv", index=False)


if __name__ == "__main__":
    main()
