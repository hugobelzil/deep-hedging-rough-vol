import csv
import json
from pathlib import Path

import numpy as np
import torch

from deep_hedging_rough_vol.data_loader_nn import (
    load_data,
    get_batch,
)
from deep_hedging_rough_vol.training_nn import loss_function


@torch.no_grad()
def calculate_unhedged_mse(test_data, batch_size, p0, K):

    total_loss = 0.0
    total_samples = 0

    for start in range(0, len(test_data), batch_size):

        batch_indices = np.arange(
            start,
            min(start + batch_size, len(test_data))
        )

        features, prices = get_batch(
            test_data, batch_indices
        )

        # Zero holdings in both hedging instruments
        weights = torch.zeros_like(
            prices[:, 1:, :2]
        )

        # Use the original theoretical loss function
        loss = loss_function(p0, weights, prices, K)

        total_loss += loss.item() * len(batch_indices)
        total_samples += len(batch_indices)

    return total_loss / total_samples


def main():

    data_dir = Path(__file__).resolve().parent
    project_dir = data_dir.parents[1]

    run_name = input(
        "Enter theoretical run folder name: "
    ).strip()

    run_dir = project_dir / "results" / "nn" / run_name

    with open(run_dir / "config.json", encoding="utf-8") as file:
        config = json.load(file)

    with open(run_dir / "results.csv", newline="") as file:
        results = list(csv.DictReader(file))

    baselines = {}

    for row in results:

        H = float(row["H"])
        alpha = float(row["alpha"])
        N = int(row["N"])
        p0 = float(row["p0"])

        key = (alpha, N, p0)

        if key not in baselines:

            test_path = (
                data_dir
                / f"alpha_{alpha:.1f}"
                / f"N_{N}"
                / "test.npy"
            )

            test_data = load_data(test_path)

            unhedged_mse = calculate_unhedged_mse(
                test_data=test_data,
                batch_size=config["batch_size"],
                p0=p0,
                K=config["K"],
            )

            baselines[key] = unhedged_mse

            print(
                f"H={H:.1f}, N={N}, "
                f"p0={p0:.6f}, "
                f"Unhedged MSE={unhedged_mse:.6f}"
            )

        unhedged_mse = baselines[key]
        hedged_mse = float(row["best_test_MSE"])

        improvement_pct = 100.0 * (
            1.0 - hedged_mse / unhedged_mse
        )

        row["unhedged_test_MSE"] = unhedged_mse
        row["improvement_pct"] = improvement_pct

    output_file = run_dir / "results_with_unhedged.csv"

    with open(output_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
