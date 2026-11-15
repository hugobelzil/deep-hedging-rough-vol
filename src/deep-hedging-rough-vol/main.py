import numpy as np
import torch
from training_nn import loss_function, train_loop, test_loop
from NN import SemiRecurrentNN, FullyRecurrentNN
from p0 import p0_MC

#random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

#define parameters
T = 30/365
N = 30
T_fwrd = 45/365
S0 = 100
K = 100
rho = -0.7
alpha = -0.4
V0 = 0.235*0.235
nu = 1.9
batch_size = 1024
learning_rate = 5e-3
epochs = 75
test_size = 5000

loss_fn = loss_function

# Estimate initial European call option premium
pricing_paths = 1000
p0 = p0_MC(
    M=pricing_paths,
    K=K,
    S0=S0,
    T=T,
    N=N,
    H=alpha + 0.5,
    V0=V0,
    nu=nu,
    rho=rho
)

# Choose architecture
model_type = "semi_recurrent"  # or "fully_recurrent"

# Choose stock-price representation
log_moneyness = False  # True for log(S/K)

if model_type == "semi_recurrent":
    model = SemiRecurrentNN(N, K, log_moneyness)

elif model_type == "fully_recurrent":
    model = FullyRecurrentNN(N, K, log_moneyness)

else:
    raise ValueError(f"Unknown model type: {model_type}")

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
train_loop(epochs, model, optimizer, batch_size, loss_fn, p0, K, alpha, T, N, T_fwrd, S0, V0, nu, rho)
test_loop(model, loss_fn, test_size, alpha, T, N, T_fwrd, S0, V0, nu, rho, p0, K)