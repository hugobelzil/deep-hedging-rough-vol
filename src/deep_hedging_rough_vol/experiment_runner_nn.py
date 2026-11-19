import csv
from pathlib import Path

import numpy as np
import torch

from deep_hedging_rough_vol.NN import SemiRecurrentNN, FullyRecurrentNN
from deep_hedging_rough_vol.training_nn import loss_function, train_loop, test_loop
from deep_hedging_rough_vol.data_loader_nn import load_data
from deep_hedging_rough_vol.p0 import p0_MC

def create_model(model_type, N, K, log_moneyness, log_forward_var):
    if model_type == "semi_recurrent":
        return SemiRecurrentNN(N, K, log_moneyness, log_forward_var)
    elif model_type == "fully_recurrent":
        return FullyRecurrentNN(N, K, log_moneyness, log_forward_var)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def run_experiment(model_type, log_moneyness, log_forward_var, N, K, train_data, validation_data, test_data, p0, epochs, batch_size, learning_rate, seed=42):
    # Reproducible model initialization and batch shuffling
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = create_model(model_type, N, K, log_moneyness, log_forward_var)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_loop(epochs, model, optimizer, batch_size, loss_function, p0, K, train_data, validation_data)
    test_mse = test_loop(model, loss_function, test_data, batch_size, p0, K)
    return test_mse

def run_experiments(config):

    # Dataset and results locations
    project_dir = Path(__file__).resolve().parent
    #data_dir = project_dir / "data" / "simulated"
    data_dir = project_dir
    results_file = project_dir / config.get("results_file", "nn_results.csv")

    columns = ["H", "alpha", "N", "model", "input_type", "p0", "test_MSE"]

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

            # Calculate one option premium for all four models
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

            print(f"\nH={H:.1f}, N={N}, p0={p0:.4f}")

            # Run both architectures with both input types
            for model_type in config["model_types"]:
                for log_moneyness in config["input_types"]:
                    for log_forward_var in config["forward_var_types"]:
                        stock_name = "log_moneyness" if log_moneyness else "stock"
                        variance_name = "log_forward_var" if log_forward_var else "raw_forward_var"
                        input_name = f"{stock_name}_{variance_name}"
                        print(f"Training {model_type} with {input_name}")

                        mse = run_experiment(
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
                            learning_rate=config["learning_rate"]
                        )

                        # Record the result
                        result = {
                            "H": H,
                            "alpha": alpha,
                            "N": N,
                            "model": model_type,
                            "input_type": input_name,
                            "p0": p0,
                            "test_MSE": mse
                        }
                        print(f"RESULT: {result}")
                        with open(results_file, "a", newline="") as file:
                            writer = csv.DictWriter(file, fieldnames=columns)
                            writer.writerow(result)
    print(f"\nAll experiments completed.")
    print(f"Results saved to: {results_file}")
