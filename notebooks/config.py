"""Parameters shared by all hedging strategies (market, grids, path counts, seeds, training)."""

# market
S0 = 100.0            # initial stock price
K = 100.0             # strike
T = 30 / 365          # TTM
T_fwd = 45 / 365      # TTM of forward variance
V0 = 0.235**2         # flat initial forward variance
nu = 1.9              # vol of vol
rho = -0.7            # correlation

# grid
hurst_values = (0.1, 0.2, 0.3, 0.4)   # H sweep, at N
N = 30                                # rebalancing dates of the H sweep
n_steps = (15, 30, 60, 120)           # N sweep, at H = H_ref
H_ref = 0.1

# paths
n_train = 100_000     # training paths
n_val = 10_000        # keep the epoch with the lowest validation loss
n_test = 100_000       # shared test paths, the same for every strategy
n_premium = 1_000_000

# seeds
seeds = dict(
    train=696969,        # training and validation paths (shared by every model)
    test=67676767,       # test paths (shared by every model)
    premium=686868,      # Monte Carlo paths behind p0
    full_hedge=666666,   # inner Monte Carlo of the model hedge
    snn=646464,          # shared NN weight initialisation and batch order
    nn=636363,           # NN weight initialisation and batch order
    frnn=626262,         # frNN weight initialisation and batch order
    lstm=616161,         # LSTM weight initialisation and batch order
    helix=606060,        # HELIX weight initialisation and batch order
)

# training 
epochs = 100
batch_size = 2048
learning_rate = 1e-2       # Adam, initial value
schedule = "cosine"        # "cosine" (annealed to 0 over all epochs)

# model hedge
n_inner = 4_000            # inner MC paths per date
path_batch_size = 64       # market paths per JAX batch

# NN
nn_hidden_sizes = (12, 12)            # depth = len, width = entries
nn_activation = "ReLU"                # torch.nn activation class
nn_learning_rate = learning_rate

# shared NN (chat is this fucking brillinat/!??!?!)
snn_hidden_sizes = (10, 10)           # depth = len, width = entries
snn_activation = "ReLU"               # torch.nn activation class
snn_learning_rate = learning_rate

# frNN 
frnn_hidden_sizes = (12, 12)          # depth = len, width = entries
frnn_state_size = 2                   # hidden state passed between dates
frnn_activation = "ReLU"             
frnn_learning_rate = learning_rate

# LSTM
lstm_hidden_sizes = (10, 10)
lstm_head_sizes = (15,)               # hidden layers of the output head, depth = len
lstm_head_activation = "GELU"      
lstm_learning_rate = learning_rate

# HELIX 
helix_hidden_sizes = (10, 10)         # potential MLP g_theta, depth = len, width = entries
helix_activation = "SiLU"             # smooth, since the holdings are derivatives of the price
helix_n_rates = 3                     # lift rates on F
helix_learning_rate = learning_rate
