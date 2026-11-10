import numpy as np
import torch
from scipy.stats import norm, multivariate_normal

def validate_parameters(alpha, T, N, T_fwd, S0, V0, nu, rho):
    if not (-0.5 < alpha <= 0):
        raise ValueError("alpha must be in (-0.5, 0]")

    if T <= 0:
        raise ValueError("T must be positive")

    if not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError("N must be a positive integer")

    if T_fwd <= T:
        raise ValueError("T_fwd must exceed T")

    if S0 <= 0:
        raise ValueError("S0 must be positive")

    if V0 <= 0:
        raise ValueError("V0 must be positive")

    if nu < 0:
        raise ValueError("nu must be nonnegative")

    if not (-1 <= rho <= 1):
        raise ValueError("rho must be between -1 and 1")

# Riemann-Liouville representation of fBM
def fractional_BM_paths(alpha: float,T: float, N: int):

    brownian_shocks = []
    path = []
    delta = T/N
    # Helper function for coefficients of the fBM generation
    def b(k: int):
        weight = delta**alpha
        weight *= (k**(alpha + 1) - (k - 1)**(alpha + 1)) * (1 / (alpha + 1))
        return weight

    weights = np.array([b(k) for k in range(2, N + 1)])

    i = 0
    while i != N:
        Ai, dwi = multivariate_normal.rvs(mean = [0, 0], cov = [[(delta**(2*alpha + 1))*(1/(2*alpha + 1)), (delta**(alpha + 1))/(alpha + 1)], [(delta**(alpha + 1))/(alpha + 1), delta]])

        if i == 0:
            brownian_shocks.append(dwi)
            path.append(np.sqrt(2*alpha + 1) * Ai)
            i +=1
            continue

        else:
            subset_shock = brownian_shocks[:i][::-1]
            Ai += weights[:i] @ subset_shock
            path.append(np.sqrt(2*alpha + 1)* Ai)
            brownian_shocks.append(dwi)
            i += 1

    return np.concatenate(([0.0], path)), brownian_shocks

# rough volatility process

def rough_vol_process(alpha: float, T: float, N: int, V0: float,
                      nu: float, path: np.array):

    """Converts the paths from a RL fBM to the instantaneous variance process required for rBergomi"""

    y = np.asarray(path)
    if y.shape != (N + 1,):
        raise ValueError("path must contain N+1 values")
    t = np.linspace(0.0, T, N + 1)
    return V0*np.exp(nu * y - 0.5 * nu**2 * t**(2 * alpha + 1))

#stock price process with EM scheme
def stock_price_process(S0: float, T: float, N: int, rho: float,
                          path: np.array, brownian_shocks: list):
    delta = T/N
    BM = np.asarray(brownian_shocks)
    indep_BM = norm.rvs(scale = np.sqrt(delta), size = N )
    stock_price = np.zeros(N + 1)
    stock_price[0] = S0
    for i in range(N):
      stock_price[i+1] = stock_price[i] + stock_price[i] * np.sqrt(path[i]) *(np.sqrt(1 - rho**2)*indep_BM[i] + rho*BM[i])
    return stock_price

#forward variance path
def forward_variance_paths(alpha, T, N, V0, nu, T_fwd, brownian_shocks):

    dW = np.asarray(brownian_shocks, dtype=float)
    if dW.shape != (N,):
        raise ValueError("Expected N Brownian increments.")

    t = np.arange(N) * (T / N)  # Left endpoints

    factors = 1 + (
        np.sqrt(2 * alpha + 1)
        * nu
        * (T_fwd - t)**alpha
        * dW
    )

    return V0*np.concatenate(([1.0], np.cumprod(factors)))

# func that generates batch given parameters and size and returns lists holding
def generate_batch(batch_size: int, alpha: float, T: float, N: int, T_fwrd: float,
                   S0: float, V0: float, nu: float, rho: float):
    batch_features = []
    batch_prices = []

    for _ in range(batch_size):
        path_initial, brownian_shocks = fractional_BM_paths(alpha, T, N)

        path = rough_vol_process(alpha, T, N, V0, nu, path_initial)

        stock_data = stock_price_process(S0, T, N, rho, path, brownian_shocks)

        forward_variance_data = forward_variance_paths(alpha, T, N, V0, nu, T_fwrd, brownian_shocks)

        features = np.column_stack((stock_data[:-1], forward_variance_data[:-1]))

        batch_features.append(features)

        prices = np.column_stack((stock_data, forward_variance_data))

        batch_prices.append(prices)

    x_tensor = torch.tensor(np.array(batch_features), dtype=torch.float32)
    prices_tensor = torch.tensor(np.array(batch_prices), dtype=torch.float32)

    return x_tensor, prices_tensor