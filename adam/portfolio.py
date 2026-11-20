"""Hedging P&L and statistics."""

import numpy as np

import config


def hedging_pnl(prices: np.ndarray, holdings: np.ndarray, premium: float,
                payoff: np.ndarray) -> np.ndarray:
    """final pnl = premium + sum_i holdings_i . (prices_{i+1} - prices_i) - payoff.
    """
    if holdings.shape != (prices.shape[0], prices.shape[1] - 1, prices.shape[2]):
        raise ValueError("holdings must have shape (n_paths, N, n_assets).")
    gains = np.sum(holdings * np.diff(prices, axis=1), axis=(1, 2))
    return premium + gains - payoff


def short_call_pnl(market: dict, holdings: np.ndarray, premium: float) -> np.ndarray:
    """todo comment"""
    prices = np.stack((market["S"], market["F"]), axis=-1)[..., :holdings.shape[-1]]
    payoff = np.maximum(market["S"][:, -1] - config.K, 0.0)
    return hedging_pnl(prices, holdings, premium, payoff)


def _mean_and_se(values: np.ndarray) -> tuple:
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(values.size))


def _lower_tail_mean(values: np.ndarray, probability: float) -> float:
    """tail"""
    ordered = np.sort(values)
    mass = probability * ordered.size
    count = int(np.floor(mass))
    total = np.sum(ordered[:count])
    if count < ordered.size:
        total += (mass - count) * ordered[count]
    return float(total / mass)


def pnl_summary(pnl: np.ndarray, premium_standard_error: float = 0.0) -> dict:
    """statistical stuff of pnl
    """
    pnl = np.asarray(pnl, dtype=float)
    mean, mean_se = _mean_and_se(pnl)
    mse, mse_se = _mean_and_se(pnl**2)
    q01, q05 = np.quantile(pnl, [0.01, 0.05])
    return dict(
        n_paths=pnl.size,
        mean=mean,
        mean_se=float(np.hypot(mean_se, premium_standard_error)),
        std=float(np.std(pnl, ddof=1)),
        mse=mse,
        mse_se=mse_se,
        q01=float(q01),
        q05=float(q05),
        worst_5=_lower_tail_mean(pnl, 0.05),
    )
