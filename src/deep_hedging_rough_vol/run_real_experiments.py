
from pathlib import Path

from deep_hedging_rough_vol.real_data_experiment_runner import run_experimentss


# Training parameters
epochs = 75
batch_size = 2048
learning_rate = 1e-4

# Experiment parameters
model_types = ["semi_recurrent", "fully_recurrent"]
seed = 42

# File locations
project_dir = Path(__file__).resolve().parents[2]
data_dir = project_dir / "private_data"
results_file = project_dir / "empirical_results.csv"
checkpoint_dir = project_dir / "empirical_checkpoints"

# Collect all parameters
config = {
    "epochs": epochs,
    "batch_size": batch_size,
    "learning_rate": learning_rate,
    "model_types": model_types,
    "seed": seed,
    "data_dir": data_dir,
    "results_file": results_file,
    "checkpoint_dir": checkpoint_dir,
}


def main():
    run_experiments(config)


if __name__ == "__main__":
    main()
