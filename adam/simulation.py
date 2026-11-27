"""rBergomi path simulation (hybrid scheme)"""

from contextlib import contextmanager

import numpy as np
from scipy.stats import norm, multivariate_normal

import config


@contextmanager
def seeded(seed):
    """
    simulators draw from the global generator (scipy .rvs), so seeding
    here makes them reproducible without affecting draws elsewhere.
    """
    if seed is None:
        yield
        return
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


# RIEMANN-LIOUVILLE REPRESENTATION OF FRACTIONAL BROWNIAN MOTION

def fractional_BM_paths(alpha: float, T: float, N: int, n_paths: int):
    """Rough paths (n_paths, N+1) and their Brownian increments (n_paths, N)."""
    if not -1/2 < alpha <= 0:
        raise ValueError("alpha = H - 1/2 must be in (-1/2, 0], i.e. H in (0, 1/2].")
    if N < 1 or n_paths < 1:
        raise ValueError("N and n_paths must be positive.")
    delta = T/N
    # Helper function for coefficients of the fBM generation
    def b(k: int):
        weight = delta**alpha
        weight *= (k**(alpha + 1) - (k - 1)**(alpha + 1)) * (1 / (alpha + 1))
        return weight

    weights = np.array([b(k) for k in range(2, N + 1)])

    # Sample all paths and dates together. Each pair (A_i, Delta W_i) has
    # this covariance; different dates and different paths are independent.
    covariance = [
        [delta**(2*alpha + 1) / (2*alpha + 1), delta**(alpha + 1) / (alpha + 1)],
        [delta**(alpha + 1) / (alpha + 1), delta],
    ]

    pairs = multivariate_normal.rvs(
        mean=[0, 0], cov=covariance, size=(n_paths, N)
    ).reshape(n_paths, N, 2)

    singular_integrals = pairs[:, :, 0]
    brownian_shocks = pairs[:, :, 1]

    path = np.zeros((n_paths, N + 1))
    scale = np.sqrt(2*alpha + 1)
    for i in range(N):
        # Add the weighted past increments to the current singular integral.
        # At i=0 the dot product is zero because both slices are empty.
        # Each row uses only its own past shocks. Compute all rows at once.
        history = brownian_shocks[:, :i][:, ::-1] @ weights[:i]
        path[:, i + 1] = scale * (singular_integrals[:, i] + history)

    return path, brownian_shocks

# ROUGH VOLATILITY PROCESS

def rough_vol_process(alpha: float, T: float, N: int, V0: float,
                      nu: float, path: np.ndarray):
    """Convert rough paths to variance; the last axis contains the dates."""
    t = np.linspace(0.0, T, N + 1)
    return V0*np.exp(nu * path - 0.5 * nu**2 * t**(2 * alpha + 1))


# STOCK PRICE PROCESS (EULER-MARUYAMA SCHEME)

def stock_price_process(S0: float, T: float, N: int, rho: float,
                        variance: np.ndarray, brownian_shocks: np.ndarray):
    delta = T/N
    # One independent Brownian increment for every path and time interval.
    indep_BM = norm.rvs(scale=np.sqrt(delta), size=brownian_shocks.shape)
    stock_price = np.zeros_like(variance, dtype=float)
    stock_price[:, 0] = S0
    # Keep the Euler recurrence in time, but update all paths simultaneously.
    independent_scale = np.sqrt(1 - rho**2)
    for i in range(N):
        stock_price[:, i+1] = stock_price[:, i] * (
            1 + np.sqrt(variance[:, i])
            * (independent_scale * indep_BM[:, i] + rho * brownian_shocks[:, i])
        )
    return stock_price

# FORWARD VARIANCE PATHS (EULER-MARUYAMA ON LOG(THETA) TO ENSURE POSITIVITY)

def forward_variance_paths(alpha, T, N, V0, nu, T_fwd, brownian_shocks):
    if T_fwd <= T:
        raise ValueError("T_fwd must exceed T.")

    t = np.arange(N) * (T / N)  # Left endpoints
    a_values = np.sqrt(2*alpha + 1)*nu*np.pow(T_fwd - t, alpha)

    factors = a_values * brownian_shocks
    factors -= 0.5 * a_values**2 * (T/N)
    factors = np.exp(factors)

    initial = np.ones((brownian_shocks.shape[0], 1))
    return V0*np.concatenate((initial, np.cumprod(factors, axis=-1)), axis=-1)


def simulate_market(
    H: float, N: int, n_paths: int, seed: int = None, *,
    S0: float = config.S0, T: float = config.T, V0: float = config.V0,
    nu: float = config.nu, rho: float = config.rho, T_fwd: float = config.T_fwd,
) -> dict:
    """simulate and combine all data
    """
    alpha = H - 0.5
    with seeded(seed):
        Y, dW = fractional_BM_paths(alpha, T, N, n_paths)
        V = rough_vol_process(alpha, T, N, V0, nu, Y)
        S = stock_price_process(S0, T, N, rho, V, dW)
    F = forward_variance_paths(alpha, T, N, V0, nu, T_fwd, dW)
    return dict(times=np.linspace(0.0, T, N + 1), S=S, F=F, V=V, dW=dW,
                parameters=dict(S0=S0, T=T, N=N, H=H, V0=V0, nu=nu, rho=rho,
                                T_fwd=T_fwd, K=config.K))


def test_market(H: float, N: int) -> dict:
    """The shared test set: same seed and size for every strategy."""
    return simulate_market(H, N, config.n_test, config.seeds["test"])
