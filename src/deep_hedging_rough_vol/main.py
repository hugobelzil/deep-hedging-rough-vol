from deep_hedging_rough_vol.experiment_runner_nn import run_experiments

# Financial parameters
T = 30 / 365
S0 = 100
K = 100
rho = -0.7
V0 = 0.235**2
nu = 1.9

# Training parameters
epochs = 75
batch_size = 1024
learning_rate = 5e-3
pricing_paths = 1000000

# Experiment parameters
alphas = [-0.4, -0.3, -0.2, -0.1]
trading_periods = [15, 30, 60, 120]

model_types = ["semi_recurrent", "fully_recurrent"]
input_types = [False, True]  # Stock price / log-moneyness
forward_var_types = [False, True]

# Collect all parameters
config = {
    "T": T,
    "S0": S0,
    "K": K,
    "rho": rho,
    "V0": V0,
    "nu": nu,
    "epochs": epochs,
    "batch_size": batch_size,
    "learning_rate": learning_rate,
    "pricing_paths": pricing_paths,
    "alphas": alphas,
    "trading_periods": trading_periods,
    "model_types": model_types,
    "input_types": input_types,
    "forward_var_types": forward_var_types,
}

def main():
    run_experiments(config)
    
if __name__ == "__main__":
    main()