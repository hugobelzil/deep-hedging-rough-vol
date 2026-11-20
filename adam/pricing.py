"""MC pricing of the European call under rBergomi.
"""

import functools

import numpy as np
from scipy.stats import norm

import config
from simulation import fractional_BM_paths, seeded


def sample_future_noise(M: int, t_index: int, T: float, N: int, H: float) -> dict:
    """M rough paths and Brownian increments on the remaining grid."""
    remaining_steps = N - t_index
    rough_path, dW = fractional_BM_paths(
        H - 0.5, remaining_steps * (T / N), remaining_steps, M
    )
    dB = norm.rvs(scale=np.sqrt(T / N), size=dW.shape)
    return dict(Y=rough_path, dW=dW, dB=dB)


def payoffs_from_noise(
    S_t, theta, noise: dict, times: np.ndarray,
    H: float, V0: float, nu: float, rho: float, K: float,
):
    """call payoffs using fixed Monte Carlo draws.
    """
    rough_path, dW, dB = noise["Y"], noise["dW"], noise["dB"]
    variance = V0 * np.exp(theta + nu * rough_path - 0.5 * nu**2 * times**(2 * H))
    stock_price = S_t * np.ones(dW.shape[0])
    independent_scale = np.sqrt(1 - rho**2)
    for i in range(dW.shape[-1]):
        stock_price = stock_price * (
            1 + np.sqrt(variance[:, i])
            * (independent_scale * dB[:, i] + rho * dW[:, i])
        )

    return np.maximum(stock_price - K, 0.0)


def p0(
    H: float,
    N: int,
    M: int = config.n_premium,
    seed: int = config.seeds["premium"],
    batch_size: int = 10_000,
    *,
    return_stats: bool = False,
):
    """t0 call price E[(S_T - K)^+] on the same grid as the paths.
    """
    times = np.linspace(0.0, config.T, N + 1)
    theta = np.zeros(N + 1)  # obv no history at time zero
    running_mean, squared_deviations, total = 0.0, 0.0, 0
    with seeded(seed):
        for start in range(0, M, batch_size):
            count = min(batch_size, M - start)
            noise = sample_future_noise(count, 0, config.T, N, H)
            payoffs = payoffs_from_noise(
                config.S0, theta, noise, times, H, config.V0, config.nu,
                config.rho, config.K,
            )
            batch_mean = float(np.mean(payoffs))
            # combine central moments across batches to avoid cancellation.
            difference = batch_mean - running_mean
            new_total = total + count
            squared_deviations += float(np.sum((payoffs - batch_mean)**2))
            squared_deviations += difference**2 * total * count / new_total
            running_mean += difference * count / new_total
            total = new_total

    price = float(running_mean)
    if not return_stats:
        return price
    sample_std = np.sqrt(squared_deviations / (M - 1)) if M > 1 else np.nan
    return dict(price=price, standard_error=float(sample_std / np.sqrt(M)))


@functools.lru_cache(maxsize=None)
def premium(H: float, N: int) -> dict:
    """p0 with its standard error, {price, standard_error}; cached, since every strategy
    evaluated on (H, N) needs it."""
    return p0(H, N, return_stats=True)
