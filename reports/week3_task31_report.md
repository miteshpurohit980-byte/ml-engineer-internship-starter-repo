# Week 3, Task 3.1 report: a neural network from scratch, and an MLP against LightGBM

Branch `claude/week3-task31`, from `main` at a67dab2. Train and validation splits only: the test split was not opened, `models/best_model.joblib` was only read, and no Week 2 number changed.

## What was built

| File | What it is |
|---|---|
| `src/nn_from_scratch.py` | Two-layer MLP in NumPy: ReLU, softmax, cross-entropy, hand-written backprop for `W1`, `b1`, `W2`, `b2`, a two-sided finite-difference gradient check and an AdamW step. |
| `tests/test_nn_from_scratch.py` | Asserts the gradient check, that softmax rows sum to 1 and that the network learns XOR. |
| `notebooks/05_nn_basics.ipynb` | The PyTorch match, the tabular comparison, the loss curves and the diagnosis. |
| `src/mlp_runs.py`, `tests/test_mlp_runs.py` | The six tracked runs and three small tests. |
| `reports/week3_mlp_runs.csv`, `reports/week3_mlp_curves.csv` | One row per run with its full config, and the loss per epoch. |
| `reports/figures/nn_loss_curves.png` | Train against validation loss for each run. |

## 1. NumPy network

- It learns XOR: the loss goes from 0.599 to 0.0003 in 500 steps and the four predictions match the targets.
- **Gradient check** (two-sided differences, `e = 1e-5`, 20 random rows, 4 inputs, 6 hidden units, 3 classes). The relative error is `norm(a - n) / (norm(a) + norm(n))` per tensor:

| Tensor | Relative error |
|---|---|
| `W1` | 7.3e-11 |
| `b1` | 6.0e-11 |
| `W2` | 4.8e-11 |
| `b2` | 2.7e-11 |

Worst: **7.3e-11**, against the limit of 1e-5. Taken weight by weight, the worst `|a - n| / (|a| + |n|)` is 5.3e-9. The test asserts below 1e-5 and also below 1e-6, so a drift shows up early.

## 2. PyTorch match

Same data (200 `make_moons` points), same starting weights (copied from NumPy, because the two libraries draw random numbers differently), AdamW with learning rate 0.01 and the default weight decay, full batch, `CrossEntropyLoss`, 64-bit floats. The largest difference over all 201 loss values is **1.7e-16**, so the curves are the same curve.

## 3. Six tracked runs (validation split)

Inputs: the repo's pipeline with the `binned` group (the group Week 2 kept), fitted on train only, 32 columns. Model: `Linear(32, 64)`, ReLU, Dropout, `Linear(64, 2)`. AdamW (weight decay 0.01), `CrossEntropyLoss`, seed 42, at most 40 epochs. Runs 1 to 4 are scored at epoch 40. Runs 5 and 6 stop after 5 epochs without a validation-loss gain and keep the best epoch.

| Run | Change from run 1 | Epochs run | Best epoch | PR-AUC | ROC-AUC | Brier | Val loss, last |
|---|---|---|---|---|---|---|---|
| 1 base | dropout 0.2, lr 0.001, batch 256 | 40 | 6 | 0.2040 | 0.7912 | 0.0346 | 0.1403 |
| 2 | dropout 0.5 | 40 | 10 | 0.2154 | 0.7904 | 0.0340 | 0.1375 |
| 3 | lr 0.01 | 40 | 4 | 0.1535 | 0.7425 | 0.0362 | 0.1601 |
| 4 | batch 64 | 40 | 4 | 0.1953 | 0.7797 | 0.0350 | 0.1447 |
| 5 | early stopping, patience 5 | 11 | 6 | 0.2290 | 0.7927 | 0.0336 | 0.1352 |
| 6 | dropout 0.5 and early stopping | 15 | 10 | 0.2265 | 0.7925 | 0.0336 | 0.1358 |

**Tracking.** MLflow 3.19 installed, but only with `pip install mlflow --ignore-installed blinker` (the system `blinker` was installed by Debian and pip could not remove it). It refuses its plain file store ("maintenance mode"), so the runs are logged to a local SQLite file, `mlruns.db`, which is not committed. The committed record is `reports/week3_mlp_runs.csv`, which holds the whole config of each run. `python -m src.mlp_runs` writes it, and running it twice gave a byte-identical file. The environment also blocks MLflow's telemetry host, which has no effect on the runs.

## 4. MLP against LightGBM, validation split

| Model | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| Tuned LightGBM (saved bundle) | 0.2401 | 0.7905 | 0.0334 (calibrated on these same rows) |
| MLP, best run (run 5) | 0.2290 | 0.7927 | 0.0336 |
| MLP, run 1 | 0.2040 | 0.7912 | 0.0346 |

The anomaly rate is 0.0392, so that is the PR-AUC of a coin flip. Always predicting that rate gives a Brier score of 0.0377.

The MLP does not beat LightGBM on PR-AUC. The best run is 0.011 behind and the runs without early stopping are 0.025 to 0.086 behind. ROC-AUC is level at about 0.79 for most runs. With 147 validation positives and a cross-validation PR-AUC standard deviation of about 0.04, a gap of 0.01 is inside the noise. I did not test it, so the safe reading is "no better, probably slightly worse". Runs 5 and 6 choose their stopping epoch on the validation split and are scored on it, so they are somewhat optimistic. I ran six configurations and did not tune further to close the gap.

## 5. What the loss curves say

Mild overfitting that starts early. In all six runs the validation loss bottoms out between epoch 4 and epoch 10 and then rises while the train loss keeps falling.

- Run 1: validation loss 0.1349 at epoch 6 and 0.1403 at epoch 40; the train-validation gap at epoch 40 is 0.018.
- Run 3 (lr 0.01) overfits fastest: validation loss 0.160 and a gap of 0.050 at epoch 40.
- Dropout 0.5 cuts the late rise (0.0023 against 0.0054) and moves the best epoch from 6 to 10.
- Early stopping keeps the gap at about 0.007 and gave the best PR-AUC.
- Early stopping together with dropout 0.5 is no better than early stopping alone, so the two regularizers did not add up here.

## 6. Why the MLP needs this much tuning on tabular data

The full version is in the notebook, in plain words. In short:

- A tree asks about one column at a time and finds sharp cut-offs by itself, and the signal here is a few columns with sharp cut-offs (`error_code` above all). An MLP builds the same steps out of smooth ReLU pieces and needs more rows to do it. This data has 685 training anomalies.
- Trees do not care about column scale. An MLP only trains well with capped, scaled and one-hot inputs.
- An MLP has more settings that interact (width, depth, dropout, learning rate, batch size, weight decay, stopping rule). Changing only the learning rate cost 0.05 PR-AUC here, and changing the dropout moved it by about 0.01.
- It starts from random weights, so one run is one draw. I used one seed.
- It tends to do better with many rows, or with images, text or sequences. None of that applies here.

## What I did not do

No test of the MLP gap, no seeds beyond 42, no class weights, no weight-decay, width or depth search, and no calibration step for the MLP.

## Checks

- `ruff check .`: All checks passed.
- `python -m pytest`: 82 passed, 3 warnings.
