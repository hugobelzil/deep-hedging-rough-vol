import numpy as np
import torch

from simulated_data import (
    fractional_BM_paths,
    rough_vol_process,
    stock_price_process,
    forward_variance_paths,
)


def generate_batch(batch_size, alpha, T, N, T_fwrd, S0, V0, nu, rho):

    Y, dW = fractional_BM_paths(alpha, T, N, batch_size)

    V = rough_vol_process(alpha, T, N, V0, nu, Y, dW)

    S = stock_price_process(S0, T, N, rho, V, dW)

    F = forward_variance_paths(
        alpha, T, N, V0, nu, T_fwrd, dW
    )

    prices = np.stack((S, F), axis=-1)

    prices = torch.tensor(prices, dtype=torch.float32)

    features = prices[:, :-1, :]

    return features, prices