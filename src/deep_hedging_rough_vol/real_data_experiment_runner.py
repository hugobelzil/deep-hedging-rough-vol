"""Run empirical deep-hedging experiments on historical SPX option episodes."""

import csv
from pathlib import Path

import numpy as np
import torch

from deep_hedging_rough_vol.NN import (
    SemiRecurrentNN,
    FullyRecurrentNN,
)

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

    if total_samples == 0:
        raise ValueError("The test dataset is empty.")

    return total_squared_error / total_samples


def run_experiment(
    model_type,
    train_loader,
    val_loader,
    test_loader,
    epochs,
    learning_rate,
    device,
    checkpoint_dir,
    seed=42,
):
    """Train one model, select its best validation epoch, then test it."""

    # Reproducibility
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = create_model(model_type).to(device)

    """ optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )"""
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    best_val_mse = float("inf")
    best_epoch = 0

    checkpoint_path = checkpoint_dir / f"{model_type}_best.pt"

    for epoch in range(1, epochs + 1):

        train_mse = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
        )

        val_mse = evaluate(
            model,
            val_loader,
            device,
        )

        # Select checkpoint using validation data only
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint_path,
            )

        print(
            f"{model_type} | "
            f"Epoch {epoch}/{epochs} | "
            f"Train MSE: {train_mse:.6f} | "
            f"Validation MSE: {val_mse:.6f}"
        )

    if best_epoch == 0:
        raise RuntimeError(
            f"No checkpoint was saved for {model_type}. "
            "Check that epochs is greater than zero and validation data is non-empty."
        )

    # Load the best validation checkpoint
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    )

    # Evaluate test data only after model selection
    test_mse = evaluate(
        model,
        test_loader,
        device,
    )

    return best_epoch, best_val_mse, test_mse


def run_experiments(config):
    """Run all requested empirical model experiments."""

    project_dir = Path(__file__).resolve().parent

    data_dir = Path(
        config.get("data_dir", project_dir / "private_data")
    )

    results_file = Path(
        config.get(
            "results_file",
            project_dir / "empirical_results.csv",
        )
    )

    checkpoint_dir = Path(
        config.get(
            "checkpoint_dir",
            project_dir / "empirical_checkpoints",
        )
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")
    print(f"Loading empirical data from: {data_dir}")

    # Load the three chronological data splits
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=config["batch_size"],
        data_dir=data_dir,
    )

    if len(train_loader.dataset) == 0:
        raise ValueError("The training dataset is empty.")

    if len(val_loader.dataset) == 0:
        raise ValueError("The validation dataset is empty.")

    if len(test_loader.dataset) == 0:
        raise ValueError("The test dataset is empty.")

    # Calculate unhedged test baseline
    baseline_mse = unhedged_mse(
        test_loader,
        device,
    )

    print(f"Unhedged test MSE: {baseline_mse:.6f}")

    columns = [
        "model",
        "best_epoch",
        "validation_MSE",
        "test_MSE",
        "unhedged_test_MSE",
        "improvement_pct",
    ]

    results = []

    model_types = config.get(
        "model_types",
        ["semi_recurrent", "fully_recurrent"],
    )

    with open(
        results_file,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()

        for model_type in model_types:

            print(f"\nTraining {model_type} model")

            best_epoch, best_val_mse, test_mse = run_experiment(
                model_type=model_type,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                epochs=config["epochs"],
                learning_rate=config["learning_rate"],
                device=device,
                checkpoint_dir=checkpoint_dir,
                seed=config.get("seed", 42),
            )

            if baseline_mse > 0:
                improvement_pct = (
                    (baseline_mse - test_mse)
                    / baseline_mse
                    * 100
                )
            else:
                improvement_pct = float("nan")

            row = {
                "model": model_type,
                "best_epoch": best_epoch,
                "validation_MSE": best_val_mse,
                "test_MSE": test_mse,
                "unhedged_test_MSE": baseline_mse,
                "improvement_pct": improvement_pct,
            }

            writer.writerow(row)
            file.flush()

            results.append(row)

            print(f"\nResults for {model_type}:")
            print(f"Best epoch: {best_epoch}")
            print(f"Best validation MSE: {best_val_mse:.6f}")
            print(f"Test MSE: {test_mse:.6f}")
            print(f"Unhedged test MSE: {baseline_mse:.6f}")
            print(f"Improvement: {improvement_pct:.2f}%")

    print(f"\nResults saved to: {results_file}")
    print(f"Checkpoints saved to: {checkpoint_dir}")

    return results