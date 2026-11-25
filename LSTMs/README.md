# Shared-cell LSTM experiments

Edit the `config` dictionary near the top of `runner.py`, then run it from the
repository root with the `rough-vol` environment active:

```powershell
python -B LSTMs/runner.py
```

There are no command-line options or argument parsing. Like the cleaned branch's
experiment runner, `run_experiments(config)` reads an ordinary Python dictionary.
The default is all 16 H x N configurations with the stacked LSTM:

```python
"hurst_values": [0.1, 0.2, 0.3, 0.4],
"trading_periods": [15, 30, 60, 120],
"model_types": ["stacked"],
"configurations": None,
```

Change `model_types` to `["ia"]` for IA, or `["ia", "stacked"]` for both
architectures (32 training runs on the full grid, sharing p0 within each pair).
The standard shared-cell model is available as `"standard"`.
Shorten `hurst_values` and `trading_periods` for a Cartesian subset, or set
`configurations` to an explicit list of pairs:

```python
"configurations": [(0.1, 30), (0.4, 120)],
```

Training settings, seed, device and paths are in the same dictionary. Set
`"dry_run": True` to check the selected datasets without training. Default paths
are relative to the script, so the working directory does not affect them.
You can also call the function directly from Python:

```python
from LSTMs.runner import config, run_experiments

run_experiments({**config, "model_types": ["ia"], "configurations": [(0.1, 30)]})
```

## Training and comparison settings

The defaults match `cleaned:src/deep_hedging_rough_vol/main.py` and its training
loop for 75 epochs, Adam with learning rate **5e-3**, batch size **1024**, seed 42,
NumPy permutation at each epoch, float32 batches, and sample-weighted mean MSE.
The final partial batch is included: 90,000 paths give **88 updates per epoch**.
There is no early stopping or learning-rate schedule.

Each existing `data/simulated/alpha_*/N_*/train.npy` must contain 100,000 paths.
The runner uses the **first 90,000 for training** and the **last 10,000 for
validation**, preserving the notebooks' split. It uses every path in the
separate `test.npy` for evaluation after training. Datasets are memory-mapped;
only one batch is copied to float32 and transferred to the selected device.
The runner never regenerates the saved datasets.

As requested, pricing uses **1,000,000 new paths** per H/N pair, rather than the
cleaned branch's 10,000 default. The seed is reset to 42 before each estimate;
pricing batches contain 1,000 paths, matching the cleaned estimator's default.
The local pricing functions and their stock/rough-volatility simulators match
the corresponding cleaned implementations. Both architectures use the same
premium when trained together. Seeds are reset before each architecture so
running a subset does not change that architecture's initialization or shuffle.

The standard and IA models use hidden size 32 and output scaling `[1, 100]`.
The stacked model uses two cells with hidden size 10, trainable initial hidden
and cell states, and a shared `10 -> 15 -> 2` GELU head. Its forward-variance
holding is scaled by the Black-Scholes-inspired factor
`S0 * sqrt(T) / (2 * sqrt(2 * pi * V0))` (about 24.33 with the default market).
All models use `log(S/K)`, `log(F/F0)`, and normalized TTM/T. IA concatenates
the current inputs to the hidden state before its hedge head.
The cleaned NN models discard TTM and output unscaled holdings; these are
architectural/parameterization differences, so matching the training settings
does not make the models identical. F0 is now taken separately for each path,
which gives the same features on the existing constant-F0 datasets. The
variance-holding scale works on the model's device and dtype.

Financial parameters remain S0=K=100, T=30/365, V0=0.235², nu=1.9, rho=-0.7;
the saved forward-variance asset has maturity 45/365.
Fixed seeds support reproducibility within the same datasets, code and software/
device environment; CPU and CUDA results need not be bit-for-bit identical.

## Saved results

Every invocation creates a new timestamped folder, preserving earlier runs:

```text
LSTMs/
  runner.py
  shared_cell.py
  stacked_cells.py
  notebooks/                       # Remaining H=0.05 dataset assets and generator
  result/
    <timestamp>/
      config.json
      environment.json             # Versions, device, Git references
      source/                      # Snapshot of runner, models, pricing, simulator
      results.csv                  # One row per completed training run
      H_0.1/
        N_30/
          pricing.json             # Shared premium, seed, MC settings
          stacked/                 # Or standard/ and/or ia/
            best.pt
            last.pt
            history.csv
            metrics.json
```

`best.pt` stores the model/optimizer states at the **lowest validation-MSE
epoch** (first epoch wins a tie). `last.pt` stores the latest **completed epoch**,
including the final epoch after normal completion. Both are saved during
training with complete-write-then-replace updates, and include architecture,
preprocessing, premium, epoch and loss histories. The final model is stored as
reloadable weights plus its construction settings, rather than a pickled model
object. Training always runs the requested number of epochs.

Both checkpoints are evaluated on test data. `results.csv` and `metrics.json`
distinguish `best_test_MSE` and `last_test_MSE`; test MSE never selects the best
checkpoint. The terminal shows live batch progress, train/validation losses,
best epoch, elapsed time and ETA, followed by a summary table. An asterisk marks
a new best-validation epoch. Redirected output uses ordinary readable lines.
Generated results are ignored by Git. New checkpoints live inside their run
folders; the legacy root-level checkpoints have been removed.

Reload either checkpoint from the repository root:

```python
import torch
from LSTMs.shared_cell import IA_LSTMHedger, LSTMHedger, hedging_loss_scaled
from LSTMs.stacked_cells import StackedCells_LSTM

checkpoint = torch.load("LSTMs/result/<timestamp>/H_0.1/N_30/ia/best.pt",
                        map_location="cpu", weights_only=True)
model_class = {"standard": LSTMHedger, "ia": IA_LSTMHedger,
               "stacked": StackedCells_LSTM}[checkpoint["model_type"]]
model = model_class(hidden_size=checkpoint["hidden_size"],
                    strike=checkpoint["strike"],
                    log_moneyness=checkpoint["log-moneyness"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
# For actual holdings: model(prices) * prices.new_tensor(checkpoint["holdings_scale"])
# The model-specific runner loss applies this scaling during evaluation.
```

The per-configuration training notebooks have been removed. Use the runner for
new matched-setting experiments. The separate H=0.05 dataset assets and generator
remain under `LSTMs/notebooks/N=60 H=0.05/`.

Run the small runner checks with:

```powershell
python -B -m unittest discover -s LSTMs/tests -v
```
