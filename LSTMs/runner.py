"""Train shared-cell LSTM hedgers over an editable H x N experiment grid."""

import sys

# Also prevent bytecode files when launched with plain `python runner.py`.
sys.dont_write_bytecode = True

import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

if __package__:
    from .shared_cell import IA_LSTMHedger, LSTMHedger, hedging_loss_scaled
    from .stacked_cells import StackedCells_LSTM, hedging_loss_vega_scaled
else:
    from shared_cell import IA_LSTMHedger, LSTMHedger, hedging_loss_scaled
    from stacked_cells import StackedCells_LSTM, hedging_loss_vega_scaled

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "data" / "simulated"))
from p0 import p0_MC


# Edit this dictionary before running the script, like cleaned's main.py.
config = {
    "hurst_values": [0.1, 0.2, 0.3, 0.4],
    "trading_periods": [15, 30, 60, 120],
    "model_types": ["stacked"],  # e.g. ["stacked"] or ["ia", "stacked"]
    # None uses the full H x N grid. Example subset: [(0.1, 30), (0.4, 120)].
    "configurations": [(0.1, 30)],
    "epochs": 75,
    "batch_size": 1024,
    "learning_rate": 5e-3,
    "pricing_paths": 1_000_000,
    "pricing_batch_size": 1000,
    "hidden_size": 32,
    "stacked_hidden_size": 10,
    "seed": 42,
    "device": "auto",
    "threads": None,
    "data_dir": PROJECT_ROOT / "data" / "simulated",
    "result_dir": Path(__file__).resolve().parent / "result",
    "dry_run": False,
}

TRAIN_PATHS = 90_000
VAL_PATHS = 10_000
MARKET = dict(S0=100.0, T=30 / 365, V0=0.235**2, nu=1.9, rho=-0.7) #market params from the paper
STRIKE = 100.0
MODEL_CLASSES = {"standard": LSTMHedger, "ia": IA_LSTMHedger, "stacked": StackedCells_LSTM}


def holdings_scale(model):
    if isinstance(model, StackedCells_LSTM):
        factor = MARKET["S0"] * math.sqrt(MARKET["T"]) / (2 * math.sqrt(2 * math.pi * MARKET["V0"]))
        return [1.0, factor]
    return [1.0, 100.0]


def model_loss(model, prices, option_price):
    if isinstance(model, StackedCells_LSTM):
        return hedging_loss_vega_scaled(model, prices, STRIKE, option_price,
                                        MARKET["S0"], MARKET["V0"], MARKET["T"])
    return hedging_loss_scaled(model, prices, STRIKE, option_price)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Console:
    """A live batch line in terminals and readable epoch tables in log files."""

    def __init__(self):
        self.live = sys.stdout.isatty()
        self.last_update = 0.0

    def clear(self):
        if self.live:
            print("\r" + " " * 100 + "\r", end="", flush=True)

    def progress(self, phase, completed, total, start):
        now = time.perf_counter()
        if not self.live or (now - self.last_update < 0.5 and completed < total):
            return
        self.last_update = now
        fraction = completed / total
        filled = int(24 * fraction)
        bar = "#" * filled + "-" * (24 - filled)
        eta = (now - start) * (total - completed) / max(completed, 1)
        print(f"\r  {phase:<10} [{bar}] {100 * fraction:5.1f}%  ETA {duration(eta)}", end="", flush=True)

    def panel(self, title, lines):
        self.clear()
        print("\n" + "=" * 88)
        print(f"  {title}")
        print("-" * 88)
        for line in lines:
            print(f"  {line}")
        print("=" * 88, flush=True)


def dataset_folder(config, h, n):
    return Path(config['data_dir']) / f"alpha_{h - 0.5:.1f}" / f"N_{n}"


def inspect_dataset(path, n, training=False):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Generate the saved datasets first.")
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.ndim != 3 or data.shape[1:] != (n + 1, 3) or len(data) < 1:
        raise ValueError(f"{path}: expected nonempty [paths, {n + 1}, 3], got {data.shape}.")
    if training and len(data) != TRAIN_PATHS + VAL_PATHS:
        raise ValueError(f"{path}: expected exactly {TRAIN_PATHS + VAL_PATHS:,} paths, got {len(data):,}.")
    if not np.allclose(data[0, :, 2], np.linspace(1, 0, n + 1), atol=1e-6):
        raise ValueError(f"{path}: expected normalized TTM/T from 1 to 0.")
    if not np.allclose(data[0, 0, :2], [MARKET["S0"], MARKET["V0"]]):
        raise ValueError(f"{path}: initial spot/forward variance differ from the pricing parameters.")
    return data


def load_batch(data, indices, device):
    # Like cleaned/src: memory-map the dataset, copy only one batch, use float32.
    batch = np.array(data[indices], dtype=np.float32, copy=True)
    if not np.isfinite(batch).all() or (batch[:, :, :2] <= 0).any():
        raise ValueError("Encountered nonfinite data or nonpositive stock/variance prices in a log-input model.")
    return torch.from_numpy(batch).to(device)


def evaluate(model, data, config, option_price, device, console):
    model.eval()
    total = 0.0
    start_time = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(data), config['batch_size']):
            stop = min(start + config['batch_size'], len(data))
            prices = load_batch(data, slice(start, stop), device)
            loss = model_loss(model, prices, option_price)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite evaluation loss.")
            total += value * len(prices)
            console.progress("Evaluating", stop, len(data), start_time)
    console.clear()
    return total / len(data)


def save_checkpoint(path, checkpoint):
    # Replace only after a complete write, preserving the previous epoch on interruption.
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train_model(model_name, h, n, train_data, val_data, test_data, option_price, config, device, output_dir, console):
    # Reset for every run so choosing a subset or reversing model order cannot change it.
    seed_everything(config['seed'])
    hidden_size = config['stacked_hidden_size'] if model_name == 'stacked' else config['hidden_size']
    model = MODEL_CLASSES[model_name](hidden_size=hidden_size, strike=STRIKE, log_moneyness=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    output_dir.mkdir(parents=True, exist_ok=False)
    train_losses, val_losses = [], []
    best_loss, best_epoch = float("inf"), 0
    started = time.perf_counter()
    console.panel(f"{model_name.upper()} shared cell | H={h:.1f} | N={n}", [
        f"Parameters: {sum(p.numel() for p in model.parameters()):,} | p0={option_price:.8f} | device={device}",
        f"Training: {len(train_data):,} | validation: {len(val_data):,} | test: {len(test_data):,}",
        f"Checkpoints: {output_dir}",
    ])
    print("  Epoch       Train MSE       Val MSE      Best val   Best epoch    Elapsed        ETA")
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        # Match cleaned/src's NumPy permutation and keep the final partial batch.
        indices = np.random.permutation(len(train_data))
        total = 0.0
        epoch_started = time.perf_counter()
        for start in range(0, len(train_data), config['batch_size']):
            batch_indices = indices[start:start + config['batch_size']]
            prices = load_batch(train_data, batch_indices, device)
            optimizer.zero_grad()
            loss = model_loss(model, prices, option_price)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite training loss in {model_name}, H={h}, N={n}, epoch={epoch}.")
            loss.backward()
            optimizer.step()
            total += value * len(batch_indices)
            console.progress("Training", min(start + config['batch_size'], len(train_data)), len(train_data), epoch_started)
        console.clear()
        train_losses.append(total / len(train_data))
        val_losses.append(evaluate(model, val_data, config, option_price, device, console))
        improved = val_losses[-1] < best_loss
        if improved:
            best_loss, best_epoch = val_losses[-1], epoch
        checkpoint = {
            "format_version": 1,
            "model_type": model_name,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_loss,
            "hidden_size": hidden_size,
            "strike": STRIKE,
            "option_price": option_price,
            "H": h,
            "alpha": round(h - 0.5, 1),
            "N": n,
            "log-moneyness": True,
            "log_forward_var": True,
            "normalized_ttm": True,
            "holdings_scale": holdings_scale(model),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "settings": serializable_settings(config),
            "market": MARKET,
        }
        if improved:
            save_checkpoint(output_dir / "best.pt", checkpoint)
        save_checkpoint(output_dir / "last.pt", checkpoint)
        with (output_dir / "history.csv").open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if epoch == 1:
                writer.writerow(["epoch", "train_MSE", "val_MSE"])
            writer.writerow([epoch, train_losses[-1], val_losses[-1]])
        elapsed = time.perf_counter() - started
        eta = elapsed / epoch * (config['epochs'] - epoch)
        marker = "*" if improved else " "
        print(f"  {epoch:3d}/{config['epochs']:<3d}{marker}  {train_losses[-1]:12.6f}  {val_losses[-1]:12.6f}  "
              f"{best_loss:12.6f}  {best_epoch:6d}     {duration(elapsed)}   {duration(eta)}", flush=True)

    # Both test results are descriptive; the checkpoint is selected only on validation.
    last_test = evaluate(model, test_data, config, option_price, device, console)
    best = torch.load(output_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    best_test = evaluate(model, test_data, config, option_price, device, console)
    result = dict(H=h, alpha=round(h - 0.5, 1), N=n, model=model_name, p0=option_price,
                  best_epoch=best_epoch, best_val_MSE=best_loss, best_test_MSE=best_test,
                  last_val_MSE=val_losses[-1], last_test_MSE=last_test,
                  epochs=config['epochs'], seconds=time.perf_counter() - started,
                  checkpoint_dir=str(output_dir))
    write_json(output_dir / "metrics.json", result)
    print(f"  Finished | best epoch {best_epoch}: test MSE={best_test:.6f} | last: test MSE={last_test:.6f}", flush=True)
    return result


def serializable_settings(config):
    return {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def git_revision(ref):
    try:
        return subprocess.check_output(["git", "rev-parse", ref], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_experiments(config):
    if config['threads'] is not None:
        torch.set_num_threads(config['threads'])
    if config['device'] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this PyTorch environment.")
    device = torch.device("cuda" if config['device'] == "auto" and torch.cuda.is_available() else
                          "cpu" if config['device'] == "auto" else config['device'])
    model_names = config["model_types"]
    configurations = config["configurations"]
    if configurations is None:
        configurations = [(h, n) for h in config["hurst_values"] for n in config["trading_periods"]]
    if not configurations or not model_names:
        raise ValueError("Select at least one configuration and architecture.")
    if any(name not in MODEL_CLASSES for name in model_names):
        raise ValueError(f"Unknown model type. Choose from {list(MODEL_CLASSES)}.")
    console = Console()
    console.panel("LSTM EXPERIMENT RUNNER", [
        f"{len(configurations)} market configurations x {len(model_names)} architecture(s) = {len(configurations) * len(model_names)} training runs",
        f"Models: {', '.join(model_names)} | epochs: {config['epochs']} | batch: {config['batch_size']} | Adam lr: {config['learning_rate']:g}",
        f"Split: {TRAIN_PATHS:,}/{VAL_PATHS:,} | pricing paths: {config['pricing_paths']:,} | seed: {config['seed']}",
        f"Device: {device} | CPU threads: {torch.get_num_threads()} | data: {config['data_dir']}",
    ])
    # Check every requested pair before spending time pricing or training the first.
    for h, n in configurations:
        folder = dataset_folder(config, h, n)
        train = inspect_dataset(folder / "train.npy", n, training=True)
        test = inspect_dataset(folder / "test.npy", n)
        print(f"  READY  H={h:.1f}  N={n:3d}  train={len(train):,}  test={len(test):,}")
    del train, test
    if config['dry_run']:
        print("\n  Dataset checks passed. Dry run: no pricing, training, or output files.")
        return None

    sweep_dir = Path(config['result_dir']) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    sweep_dir.mkdir(parents=True, exist_ok=False)
    write_json(sweep_dir / "config.json", serializable_settings(config))
    write_json(sweep_dir / "environment.json", {
        "python": sys.version, "numpy": np.__version__, "torch": str(torch.__version__),
        "device": str(device), "cuda": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
        "git_head": git_revision("HEAD"), "cleaned_reference": git_revision("cleaned"),
        "market": MARKET, "strike": STRIKE,
    })
    source_dir = sweep_dir / "source"
    source_dir.mkdir()
    for source in (Path(__file__), Path(__file__).with_name("shared_cell.py"),
                   Path(__file__).with_name("stacked_cells.py"),
                   PROJECT_ROOT / "data/simulated/p0.py", PROJECT_ROOT / "data/simulated/simulated_data.py"):
        shutil.copy2(source, source_dir / source.name)
    print(f"\n  Saving this sweep to {sweep_dir}", flush=True)
    results = []
    for i, (h, n) in enumerate(configurations, start=1):
        folder = dataset_folder(config, h, n)
        train = inspect_dataset(folder / "train.npy", n, training=True)
        test = inspect_dataset(folder / "test.npy", n)
        pair_dir = sweep_dir / f"H_{h:.1f}" / f"N_{n}"
        pair_dir.mkdir(parents=True)
        print(f"\n  [{i}/{len(configurations)}] H={h:.1f}, N={n}: estimating p0 with {config['pricing_paths']:,} paths...", flush=True)
        seed_everything(config['seed'])
        pricing_started = time.perf_counter()
        option_price = p0_MC(M=config['pricing_paths'], K=STRIKE, batch_size=config['pricing_batch_size'], H=h, N=n, **MARKET)
        write_json(pair_dir / "pricing.json", {"p0": option_price, "paths": config['pricing_paths'],
                   "seed": config['seed'], "batch_size": config['pricing_batch_size'],
                   "seconds": time.perf_counter() - pricing_started})
        print(f"  p0={option_price:.8f} | pricing time {duration(time.perf_counter() - pricing_started)}", flush=True)
        for model_name in model_names:
            result = train_model(model_name, h, n, train[:TRAIN_PATHS], train[TRAIN_PATHS:], test,
                                 option_price, config, device, pair_dir / model_name, console)
            results.append(result)
            with (sweep_dir / "results.csv").open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(result))
                if len(results) == 1:
                    writer.writeheader()
                writer.writerow(result)
    console.panel("ALL TRAINING RUNS COMPLETED", [f"Results: {sweep_dir / 'results.csv'}"])
    print("  Model       H     N    Best epoch    Best val MSE    Best test MSE    Last test MSE")
    for result in results:
        print(f"  {result['model']:<10} {result['H']:.1f}  {result['N']:4d}  {result['best_epoch']:10d}  "
              f"{result['best_val_MSE']:14.6f}  {result['best_test_MSE']:15.6f}  {result['last_test_MSE']:15.6f}")
    return sweep_dir


if __name__ == "__main__":
    run_experiments(config)
