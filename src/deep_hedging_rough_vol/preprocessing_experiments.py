from deep_hedging_rough_vol.experiment_runner_nn import run_experiments

config = {
    "alphas": [-0.4],                 # H = 0.1
    "trading_periods": [30],          # N = 30

    "model_types": ["semi_recurrent", "fully_recurrent"],
    "input_types": [False, True],
    "forward_var_types": [False, True],

    "K": 100,
    "S0": 100,
    "T": 30 / 365,
    "V0": 0.235**2,
    "nu": 1.9,
    "rho": -0.7,

    "epochs": 75,
    "batch_size": 1024,
    "learning_rate": 0.005,
    "pricing_paths": 10000,

    "results_file": "preprocessing_results.csv",
}

if __name__ == "__main__":
    run_experiments(config)