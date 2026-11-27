import csv
import json
from pathlib import Path
import sys
import subprocess
import shutil

import numpy as np
import torch
from datetime import datetime

from deep_hedging_rough_vol.NN import SemiRecurrentNN, FullyRecurrentNN
from deep_hedging_rough_vol.training_nn import (
    loss_function,
    train_loop,
    test_loop,
    test_pnl,
)
from deep_hedging_rough_vol.data_loader_nn import load_data
from deep_hedging_rough_vol.p0 import p0_MC

def create_model(model_type, N, K, log_moneyness, log_forward_var):
    if model_type == "semi_recurrent":
        return SemiRecurrentNN(N, K, log_moneyness, log_forward_var)
    elif model_type == "fully_recurrent":
        return FullyRecurrentNN(N, K, log_moneyness, log_forward_var)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def run_experiment(model_type, log_moneyness, log_forward_var, N, K, train_data, validation_data, test_data, p0, epochs, batch_size, learning_rate, checkpoint_dir, seed=42):
    # Reproducible model initialization and batch shuffling
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = create_model(model_type, N, K, log_moneyness, log_forward_var)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    training_metrics = train_loop(
        epochs, model, optimizer, batch_size, loss_function,
        p0, K, train_data, validation_data, checkpoint_dir
    )
    # Evaluate the model from the final epoch
    last_test_mse = test_loop(
        model, loss_function, test_data, batch_size, p0, K
    )
    last_pnls = test_pnl(model, test_data, batch_size, p0, K)
    np.save(checkpoint_dir / "last_test_pnl.npy", last_pnls)

    # Load the model with the lowest validation MSE
    checkpoint = torch.load(
        checkpoint_dir / "best.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    # Evaluate the best-validation model
    best_test_mse = test_loop(
        model, loss_function, test_data, batch_size, p0, K
    )
    best_pnls = test_pnl(model, test_data, batch_size, p0, K)
    np.save(checkpoint_dir / "best_test_pnl.npy", best_pnls)

    return {
        **training_metrics,
        "best_test_MSE": best_test_mse,
        "last_test_MSE": last_test_mse,
    }

def run_experiments(config):

    # Dataset and results locations
    project_dir = Path(__file__).resolve().parents[2]
    run_dir = (
        project_dir
        / "results"
        / "nn"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    # Save a snapshot of the code used for this experiment
    source_dir = run_dir / "source"
    source_dir.mkdir()

    source_files = [
        "main.py",
        "experiment_runner_nn.py",
        "training_nn.py",
        "NN.py",
        "data_loader_nn.py",
        "p0.py",
        "simulated_data.py",
    ]

    for filename in source_files:
        shutil.copy2(
            Path(__file__).resolve().parent / filename,
            source_dir / filename,
        )
    with open(run_dir / "config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    # Record the software environment and Git revision
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_head = None

    environment = {
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "git_head": git_head,
    }

    with open(run_dir / "environment.json", "w", encoding="utf-8") as file:
        json.dump(environment, file, indent=2)

    data_dir = Path(__file__).resolve().parent
    results_file = run_dir / "results.csv"

    columns = [
        "H", "alpha", "N", "model", "input_type", "p0",
        "best_epoch", "best_val_MSE", "best_test_MSE",
        "last_val_MSE", "last_test_MSE",
    ]

    # Create results file
    with open(results_file, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

    # Loop over all 16 market configurations
    for alpha in config["alphas"]:
        for N in config["trading_periods"]:

            H = alpha + 0.5
            folder = data_dir / f"alpha_{alpha:.1f}" / f"N_{N}"

            # Load the saved datasets
            train_path = folder / "train.npy"
            test_path = folder / "test.npy"

            if not train_path.exists() or not test_path.exists():
                raise FileNotFoundError(
                    f"Missing datasets in {folder}. "
                    "Run simulated_data.py first."
                )

            # Load the original datasets
            full_train_data = load_data(train_path)
            test_data = load_data(test_path)

            # Split into 90% training and 10% validation
            split_at = int(0.9 * len(full_train_data))

            train_data = full_train_data[:split_at]
            validation_data = full_train_data[split_at:]

            # Calculate one option premium shared by all eight network configurations
            np.random.seed(42)

            p0 = p0_MC(
                M=config["pricing_paths"],
                K=config["K"],
                S0=config["S0"],
                T=config["T"],
                N=N,
                H=H,
                V0=config["V0"],
                nu=config["nu"],
                rho=config["rho"]
            )

            # Save the Monte Carlo pricing information
            pair_dir = run_dir / f"H_{H:.1f}" / f"N_{N}"
            pair_dir.mkdir(parents=True, exist_ok=True)

            pricing_info = {
                "p0": p0,
                "paths": config["pricing_paths"],
                "seed": 42,
                "batch_size": 1000,
            }

            with open(pair_dir / "pricing.json", "w", encoding="utf-8") as file:
                json.dump(pricing_info, file, indent=2)

            print(f"\nH={H:.1f}, N={N}, p0={p0:.4f}")

            # Run both architectures with both input types
            for model_type in config["model_types"]:
                for log_moneyness in config["input_types"]:
                    for log_forward_var in config["forward_var_types"]:
                        stock_name = "log_moneyness" if log_moneyness else "stock"
                        variance_name = "log_forward_var" if log_forward_var else "raw_forward_var"
                        input_name = f"{stock_name}_{variance_name}"
                        print(f"Training {model_type} with {input_name}")
                        checkpoint_dir = (
                            run_dir
                            / f"H_{H:.1f}"
                            / f"N_{N}"
                            / model_type
                            / input_name
                        )
                        

                        metrics = run_experiment(
                            model_type=model_type,
                            log_moneyness=log_moneyness,
                            log_forward_var=log_forward_var,
                            N=N,
                            K=config["K"],
                            train_data=train_data,
                            validation_data=validation_data,
                            test_data=test_data,
                            p0=p0,
                            epochs=config["epochs"],
                            batch_size=config["batch_size"],
                            learning_rate=config["learning_rate"],
                            checkpoint_dir=checkpoint_dir
                        )

                        # Record the result
                        result = {
                            "H": H,
                            "alpha": alpha,
                            "N": N,
                            "model": model_type,
                            "input_type": input_name,
                            "p0": p0,
                            **metrics,
                        }
                        # Save the results for this individual experiment
                        with open(checkpoint_dir / "metrics.json", "w", encoding="utf-8") as file:
                            json.dump(result, file, indent=2)
                        print(f"RESULT: {result}")
                        with open(results_file, "a", newline="") as file:
                            writer = csv.DictWriter(file, fieldnames=columns)
                            writer.writerow(result)
    print(f"\nAll experiments completed.")
    print(f"Results saved to: {results_file}")
