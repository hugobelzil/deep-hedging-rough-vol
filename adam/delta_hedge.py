"""BS delta hedge
"""

import numpy as np
from scipy.stats import norm

import config
import portfolio


def delta_holdings(market: dict, sigma: float = np.sqrt(config.V0)) -> np.ndarray:
    """Black-Scholes call delta at dates 0, ..., N-1, shape (n_paths, N, 1)."""
    spot = market["S"][:, :-1]
    time_to_maturity = config.T - market["times"][:-1]
    d1 = (np.log(spot / config.K) + 0.5 * sigma**2 * time_to_maturity) / (
        sigma * np.sqrt(time_to_maturity)
    )
    return norm.cdf(d1)[..., None]


def delta_hedge_pnl(market: dict, premium: float,
                    sigma: float = np.sqrt(config.V0)) -> np.ndarray:
    """Short-call hedging P&L of the delta hedge on a simulate_market dict."""
    return portfolio.short_call_pnl(market, delta_holdings(market, sigma), premium)
