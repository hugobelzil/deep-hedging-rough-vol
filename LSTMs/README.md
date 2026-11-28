# LSTM training

Edit the dictionary at the top of `runner.py`, then run:

```powershell
python -B LSTMs/runner.py
```

The current selection is the stacked model at H=0.1, N=30. Set
`configurations` to `None` for the full H x N grid, or provide a list of pairs.
Available `model_types` are `standard`, `ia`, and `stacked`.

The runner loads existing local files from
`data/simulated/alpha_{H-0.5:.1f}/N_{N}/train.npy` and `test.npy`.
Paths are resolved from the repository location, independently of the working
directory. The first 90,000 training paths are used for training and the
remaining 10,000 for validation. All test paths are evaluated after training.
Datasets are memory-mapped and batches are converted to float32.
The runner does not regenerate these files.

Only the option premium p0 is estimated using newly simulated Monte Carlo
paths: by default 1,000,000 per H/N pair, shared across the selected models.

Defaults are 75 epochs, batch size 1024, Adam learning rate 0.005, and seed 42.
The final partial batch is included. Validation selects the best checkpoint;
training runs for all requested epochs. The standard and IA models use hidden
size 32 and holdings scaling [1, 100]. The stacked model uses hidden size 10
and the existing vega scaling. Model architectures and losses are defined in
`shared_cell.py` and `stacked_cells.py`.

Each invocation creates a timestamped folder under `LSTMs/result/`, containing
`results.csv` and `H_<H>/N_<N>/<model>/` folders with:

- `best.pt`: checkpoint from the lowest validation MSE.
- `last.pt`: checkpoint from the last completed epoch.
- `history.csv`: training and validation MSE per epoch.

Checkpoints include model and optimizer states, construction parameters,
premium, market parameters, holdings scaling, and loss histories. These remain
compatible with the P&L analysis notebook. The results CSV reports test MSE
for both checkpoints. Progress is printed once per epoch.

The runner uses direct NumPy loading and PyTorch saving, without dataset
preflight checks, a dry-run mode, source backups, or environment capture.

Run the small integration checks with:

```powershell
python -B -m unittest discover -s LSTMs/tests -v
```
