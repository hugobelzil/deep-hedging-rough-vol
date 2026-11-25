"""Run empirical deep-hedging experiments on historical SPX option episodes."""

import csv
from pathlib import Path

import numpy as np
import torch

from deep_hedging_rough_vol.NN import SemiRecurrentNN, FullyRecurrentNN

from deep_hedging_rough_vol.real_data_training import (
    create_dataloaders,
    train_one_epoch,
    evaluate,
)


def create_model(model_type):
    """Reuse the architectures from the theoretical experiment."""
    if model_type == "semi_recurrent":
        return SemiRecurrentNN(30, 1.0, False, False)
    elif model_type == "fully_recurrent":
        return FullyRecurrentNN(30, 1.0, False, False)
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


def run_experiment(model_type, train_loader, val_loader, test_loader,
                   epochs, learning_rate, device, checkpoint_dir, seed=42):
    """Train one model, select its best validation epoch, then test it."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = create_model(model_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val_mse = float("inf")
    best_epoch = 0
    checkpoint_path = checkpoint_dir / f"{model_type}_best.pt"

    for epoch in range(1, epochs + 1):
        train_one_epoch(model, train_loader, optimizer, device)
        val_mse = evaluate(model, val_loader, device)

        # Select a checkpoint using validation data, never test data.
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

    # Evaluate the validation-selected model only once on test data.
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    test_mse = evaluate(model, test_loader, device)
    return best_epoch, best_val_mse, test_mse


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