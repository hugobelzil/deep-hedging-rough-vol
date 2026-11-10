# Monte Carlo option pricing: original implementation by Hugo
# Adapted to work with simulated_data_new.py (also mostly adapation of Hugo's work)

"""Monte Carlo pricing of a European call under rBergomi."""

import numpy as np

from simulated_data_new import (
    fractional_BM_paths,
    rough_vol_process,
    stock_price_process,
)


def simulate_price_path(
    S0=100.0,
    T=30/365,
    N=30,
    H=0.10,
    V0=0.235**2,
    nu=1.9,
    rho=-0.7,
):
    alpha = H - 0.5

    if not 0 < H <= 0.5:
        raise ValueError("H must be in (0, 0.5].")

    rough_path, brownian_shocks = fractional_BM_paths(
        alpha, T, N
    )

    variance_path = rough_vol_process(
        alpha, T, N, V0, nu, rough_path
    )

    return stock_price_process(
        S0, T, N, rho, variance_path, brownian_shocks
    )


def p0_MC(
    M=10_000,
    K=100.0,
    **process_parameters,
):
    if M < 1:
        raise ValueError("M must be at least 1.")

    payoff_sum = 0.0

    for _ in range(M):
        prices = simulate_price_path(**process_parameters)
        payoff_sum += max(prices[-1] - K, 0.0)

    return float(payoff_sum / M)
