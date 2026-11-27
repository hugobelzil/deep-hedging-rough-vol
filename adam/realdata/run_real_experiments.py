
from pathlib import Path

import config as settings
from realdata.real_data_experiment_runner import run_experiments


# Training parameters (config.py, real data block)
epochs = settings.real_epochs
batch_size = settings.real_batch_size
learning_rate = settings.real_learning_rate

# Experiment parameters
model_types = list(settings.real_models)
seed = settings.real_seed

# File locations
project_dir = Path(__file__).resolve().parent
data_dir = project_dir / "data"
results_dir = project_dir / "results"
results_file = results_dir / "empirical_results.csv"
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
