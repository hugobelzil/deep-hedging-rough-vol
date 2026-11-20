"""rbergomi hedge
"""

import time
from pathlib import Path

import numpy as np
import jax

# JAX > FDM supremacy
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import config
import portfolio
import pricing
import simulation
from simulation import seeded

CACHE_DIR = Path(__file__).resolve().parent / "checkpoints"


def kernel_direction(times: np.ndarray, H: float, T_fwd: float):
    """Kernel direction a_t(s) / a_t(T_fwd) on the grid, for F hedge.
    """
    times = np.asarray(times, dtype=float)
    direction = np.zeros_like(times)
    if len(times) == 1:
        return direction

    alpha = H - 0.5
    offsets = times - times[0]
    direction[1:] = np.diff(offsets ** (alpha + 1)) / (
        (alpha + 1) * np.diff(times)
    )
    return direction / (T_fwd - times[0]) ** alpha


def _future_noise(n_inner, t_index, parameters, seed):
    """Inner draws for date t_index, shared by all market paths at that date."""
    stream = np.random.SeedSequence(seed, spawn_key=(int(t_index),)).generate_state(4)
    with seeded(stream):
        return pricing.sample_future_noise(
            n_inner, t_index, parameters["T"], parameters["N"], parameters["H"],
        )


def _holdings_one(
    spot, forward, theta, rough_path, dW, dB,
    times, direction, model,
):
    """Differentiate the price for one market path and trading date."""
    H, V0, nu, rho, K = model
    sqrt_variance = jnp.sqrt(V0) * jnp.exp(
        0.5 * (
            theta[:-1] + nu * rough_path[:, :-1]
            - 0.5 * nu**2 * times[:-1] ** (2 * H)
        )
    )
    shocks = jnp.sqrt(1 - rho**2) * dB + rho * dW

    def price_fn(S_t, epsilon):
        factors = 1 + sqrt_variance * jnp.exp(
            0.5 * epsilon * direction[:-1]
        ) * shocks

        def update(stock, factor):
            return stock * factor, None

        terminal, _ = jax.lax.scan(
            update, S_t * jnp.ones(dW.shape[0]), factors.T
        )
        return jnp.mean(jnp.maximum(terminal - K, 0.0))

    delta_s, directional = jax.grad(price_fn, argnums=(0, 1))(spot, 0.0)
    holdings = jnp.array([delta_s, directional / forward])
    return holdings, price_fn(spot, 0.0)

_holdings_batch = jax.jit(
    jax.vmap(
        _holdings_one,
        in_axes=(0, 0, 0, None, None, None, None, None, None),
    ),
)

def _history_weights(t_index: int, N: int, H: float, T: float) -> np.ndarray:
    alpha, delta = H - 0.5, T / N
    lag = (t_index + np.arange(N - t_index + 1))[:, None] - np.arange(t_index)[None, :]
    return delta**alpha * (lag**(alpha + 1) - (lag - 1)**(alpha + 1)) / (alpha + 1)


def full_holdings(market: dict, n_inner: int = config.n_inner,
                  seed: int = config.seeds["full_hedge"],
                  path_batch_size: int = config.path_batch_size) -> dict:
    """The model hedge on a simulate_market dict, priced with the simulated spot variance V:
    {holdings (n_paths, N, 2) in (S, F), prices (n_paths, N)} at dates 0, ..., N-1."""
    parameters = market["parameters"]
    N, H, T, V0, nu = (parameters[name] for name in ("N", "H", "T", "V0", "nu"))
    S, F, V, dW = (market[name] for name in ("S", "F", "V", "dW"))
    model = np.array([parameters[name] for name in ("H", "V0", "nu", "rho", "K")])

    holdings, prices = np.zeros((len(S), N, 2)), np.zeros((len(S), N))
    for i in range(N):
        times = market["times"][i:]
        direction = kernel_direction(times, H, parameters["T_fwd"])
        noise = _future_noise(n_inner, i, parameters, seed)
        # contribution of the observed history to log V at dates t_i, ..., t_N;
        # at t_i itself the simulated spot variance V_i is used
        theta = nu * np.sqrt(2 * H) * dW[:, :i] @ _history_weights(i, N, H, T).T
        theta[:, 0] = np.log(V[:, i] / V0) + 0.5 * nu**2 * times[0]**(2 * H)

        for start in range(0, len(S), path_batch_size):
            stop = min(start + path_batch_size, len(S))
            pad = ((0, path_batch_size - (stop - start)),)      
            batch_holdings, batch_prices = _holdings_batch(
                np.pad(S[start:stop, i], pad, mode="edge"), np.pad(F[start:stop, i], pad, mode="edge"),
                np.pad(theta[start:stop], pad + ((0, 0),), mode="edge"),
                noise["Y"], noise["dW"], noise["dB"], times, direction, model)
            holdings[start:stop, i] = np.asarray(batch_holdings)[:stop - start]
            prices[start:stop, i] = np.asarray(batch_prices)[:stop - start]
    return dict(holdings=holdings, prices=prices)


def checkpoint_path(H: float, N: int) -> Path:
    return CACHE_DIR / (f"model_hedge_H{H:g}_N{N}_n{config.n_test}_inner{config.n_inner}"
                        f"_seed{config.seeds['full_hedge']}.npz")


def test_results(H: float, N: int) -> dict:
    """Model hedge on the shared test paths (simulation.test_market), saved to CACHE_DIR:
    {holdings (n_test, N, 2), prices (n_test, N), pnl (n_test,), premium, premium_standard_error,
    seconds}. Loaded from the checkpoint when it exists."""
    path = checkpoint_path(H, N)
    if path.exists():
        with np.load(path) as saved:
            return {key: saved[key] if saved[key].ndim else saved[key].item() for key in saved.files}
    start = time.perf_counter()
    market = simulation.test_market(H, N)
    premium = pricing.premium(H, N)
    hedge = full_holdings(market)
    results = dict(holdings=hedge["holdings"], prices=hedge["prices"],
                   pnl=portfolio.short_call_pnl(market, hedge["holdings"], premium["price"]),
                   premium=premium["price"], premium_standard_error=premium["standard_error"],
                   seconds=time.perf_counter() - start)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **results)
    return results


def test_pnl(H: float, N: int) -> np.ndarray:
    """Model-hedge P&L on the shared test paths, from test_results (cached)."""
    return test_results(H, N)["pnl"]
