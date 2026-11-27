"""Run empirical deep-hedging experiments on historical SPX option episodes."""

import csv
import time
from pathlib import Path

import numpy as np
import torch

import config as settings
from frNN.frNN import FullyRecurrentNN
from LSTM.LSTM import LSTMHedger
from NN.NN import FeedForwardNN
from SNN.SNN import SharedNN

from realdata.real_data_training import (
    create_dataloaders,
    train_one_epoch,
    evaluate,
)


def create_model(model_type, N=settings.real_N):
    """Our architectures (config.py), fed the empirical features directly."""
    if model_type == "nn":
        return FeedForwardNN(N, settings.nn_hidden_sizes, settings.nn_activation)
    elif model_type == "snn":
        return SharedNN(settings.snn_hidden_sizes, settings.snn_activation)
    elif model_type == "frnn":
        return FullyRecurrentNN(N, settings.frnn_hidden_sizes, settings.frnn_activation,
                                settings.frnn_state_size)
    elif model_type == "lstm":
        return LSTMHedger(settings.lstm_hidden_sizes, settings.lstm_head_sizes,
                          settings.lstm_head_activation)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


@torch.no_grad()
def unhedged_mse(loader, device):
    """MSE of the short call with zero hedging positions."""
    total_squared_error = 0.0
    total_samples = 0

    for batch in loader:
        C0 = batch["C0"].to(device)
        CT = batch["CT"].to(device)
        total_squared_error += ((C0 - CT) ** 2).sum().item()
        total_samples += C0.size(0)

    return total_squared_error / total_samples


@torch.no_grad()
def hedging_pnl(model, loader, device):
    """Short-call P&L C0 - CT + sum_k hedge_k . dH_k of every episode, in loader order."""
    model.eval()
    pnls = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        hedges = model(batch["X"][:, :-1, :])
        pnls.append(batch["C0"] - batch["CT"] + (hedges * batch["dH"]).sum(dim=(1, 2)))
    return torch.cat(pnls).cpu().numpy().astype(np.float64)


def run_experiment(model_type, train_loader, val_loader, test_loader,
                   epochs, learning_rate, device, checkpoint_dir, seed=42,
                   print_every=5, retrain=False):
    """Train one model, select its best validation epoch, then test it.

    The test loss is also recorded every epoch for the loss curves; it is never used for selection.
    Reloads the saved model and history instead of training when both exist (unless retrain).
    """
    checkpoint_path = checkpoint_dir / f"{model_type}_best.pt"
    history_path = checkpoint_dir / f"{model_type}_history.pt"

    model = create_model(model_type).to(device)
    if not retrain and checkpoint_path.exists() and history_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        model.eval()
        return model, torch.load(history_path, weights_only=True)

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = create_model(model_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val_mse = float("inf")
    best_epoch = 0
    history = dict(model=model_type, train_losses=[], val_losses=[], test_losses=[],
                   epoch_seconds=[])
    start = last_print = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_mse = train_one_epoch(model, train_loader, optimizer, device)
        val_mse = evaluate(model, val_loader, device)
        test_mse = evaluate(model, test_loader, device)
        history["train_losses"].append(train_mse)
        history["val_losses"].append(val_mse)
        history["test_losses"].append(test_mse)
        history["epoch_seconds"].append(time.perf_counter() - epoch_start)

        # Select a checkpoint using validation data, never test data.
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

        if epoch % print_every == 0 or epoch == epochs:
            now = time.perf_counter()
            print(f"  [{model_type}] epoch {epoch:03d}/{epochs}: train = {train_mse:.2f}, "
                  f"validation = {val_mse:.2f}, test = {test_mse:.2f} "
                  f"({now - last_print:.0f} s for these epochs, {now - start:.0f} s total)",
                  flush=True)
            last_print = now

    # Evaluate the validation-selected model only once on test data.
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.eval()
    test_mse = evaluate(model, test_loader, device)
    history.update(best_epoch=best_epoch, validation_MSE=best_val_mse, test_MSE=test_mse,
                   seconds=time.perf_counter() - start)
    torch.save(history, history_path)
    return model, history


def run_experiments(config):
    """Compare architectures and save one final results CSV."""
    project_dir = Path(__file__).resolve().parent
    data_dir = Path(config.get("data_dir", project_dir))
    results_file = Path(config.get("results_file", project_dir / "empirical_results.csv"))
    checkpoint_dir = Path(config.get("checkpoint_dir", project_dir / "empirical_checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=config["batch_size"],
        data_dir=config["data_dir"],
)

    # The same unhedged benchmark is used for every architecture.
    baseline_mse = unhedged_mse(test_loader, device)

    columns = [
        "model", "best_epoch", "validation_MSE", "test_MSE",
        "unhedged_test_MSE", "improvement_pct",
    ]

    with open(results_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        #didnt finish this :DDD
        writer.writeheader()

        models, histories = {}, {}
        for model_type in config["model_types"]:
            print(model_type, flush=True)
            models[model_type], histories[model_type] = run_experiment(
                model_type, train_loader, val_loader, test_loader,
                config["epochs"], config["learning_rate"], device, checkpoint_dir,
                seed=config["seed"], retrain=config.get("retrain", False),
            )
            history = histories[model_type]
            writer.writerow({
                "model": model_type,
                "best_epoch": history["best_epoch"],
                "validation_MSE": history["validation_MSE"],
                "test_MSE": history["test_MSE"],
                "unhedged_test_MSE": baseline_mse,
                "improvement_pct": 100 * (1 - history["test_MSE"] / baseline_mse),
            })
            file.flush()

    return models, histories, (train_loader, val_loader, test_loader), device
