import numpy as np
import torch
from simulated_data_new import *
from training_nn import *
from NN import*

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

#change later by simualtion ourselves!!!! this is for H = 0.1
p0 = 2.39

#validate parameters choice
validate_parameters(alpha, T, N, T_fwrd, S0, V0, nu, rho)

model = MyModule(N)

loss_fn = loss_function
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
train_loop(epochs, model, optimizer, batch_size, loss_fn, p0, K, alpha, T, N, T_fwrd, S0, V0, nu, rho)
test_loop(model, loss_fn, test_size, alpha, T, N, T_fwrd, S0, V0, nu, rho, p0, K)