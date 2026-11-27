"""HELIX
"""

import math

import torch
from torch import nn

import config


def mlp(width: int, hidden_sizes, out: int, activation: str) -> nn.Sequential:
    layers = []
    for size in hidden_sizes:
        layers += [nn.Linear(width, size), getattr(nn, activation)()]
        width = size
    layers.append(nn.Linear(width, out))
    return nn.Sequential(*layers)


def bs_call(spot: torch.Tensor, strike: float, total_variance: torch.Tensor) -> torch.Tensor:
    """Black-Scholes european call with zero rates"""
    sd = total_variance.clamp_min(1e-12).sqrt()
    d1 = (torch.log(spot / strike) + 0.5 * total_variance) / sd
    return spot * torch.special.ndtr(d1) - strike * torch.special.ndtr(d1 - sd)


class HelixHedger(nn.Module):
    EVAL_CHUNK = 8192            # paths per pass when no training graph is needed

    def __init__(self, N: int, hidden_sizes, activation: str, n_rates: int,
                 T: float = config.T, strike: float = config.K):
        super().__init__()
        self.N, self.T, self.strike = N, float(T), float(strike)
        # lift rates, log-spaced from 0.5/T to 2/dt, learnable (on a log scale)
        rates = torch.logspace(math.log10(0.5 / T), math.log10(2 * N / T), n_rates)
        self.log_rates = nn.Parameter(rates.log())
        n_features = 3 + n_rates                       # tau, log S/K, log F, Z (F channel only)
        self.potential = mlp(n_features, hidden_sizes, 1, activation)

    @property
    def rates(self) -> torch.Tensor:
        return self.log_rates.exp()

    def lift(self, log_forward: torch.Tensor) -> torch.Tensor:
        """Z_k[i] = sum_{m<k} exp(-lambda_i (t_k - t_{m+1})) (log F_{m+1} - log F_m)"""
        increments = log_forward[:, 1:self.N] - log_forward[:, :self.N - 1]     # m = 0, ..., N-2
        k = torch.arange(self.N, device=log_forward.device)[:, None]
        m = torch.arange(self.N - 1, device=log_forward.device)[None, :]
        lag = (k - m - 1).clamp(min=0) * (self.T / self.N)                     # t_k - t_{m+1}
        weights = torch.exp(-self.rates[:, None, None] * lag) * (m < k)        # [rates, N, N-1]
        return torch.einsum("ikm,bm->bki", weights.to(log_forward.dtype), increments)

    def _holdings(self, prices: torch.Tensor, keep_graph: bool) -> torch.Tensor:
        with torch.enable_grad():
            spot = prices[:, :self.N, 0].detach().requires_grad_(True)
            variance = prices[:, :self.N, 1].detach().requires_grad_(True)
            current = torch.stack((spot.log(), variance.log()), dim=-1)          # [paths, N, 2]
            lift = self.lift(prices[..., 1].detach().log())
            # vert bump: the latest increment in Z_k ends at the current F_k (k >= 1)
            has_increment = torch.arange(self.N, device=prices.device) >= 1
            lift = lift + ((current[..., 1] - current[..., 1].detach()) * has_increment)[..., None]

            tau = 1.0 - torch.arange(self.N, dtype=prices.dtype, device=prices.device) / self.N
            features = torch.cat((tau.expand(len(prices), self.N)[..., None],
                                  current[..., :1] - math.log(self.strike), current[..., 1:],
                                  lift), dim=-1)
            sigma0_squared = prices[:, :1, 1].detach()                         # each path's F_{t_0}
            total_variance = sigma0_squared * self.T * tau * torch.exp(self.potential(features)[..., 0])
            price = bs_call(spot, self.strike, total_variance)
            delta_s, delta_f = torch.autograd.grad(price.sum(), (spot, variance), create_graph=keep_graph)
            holdings = torch.stack((delta_s, delta_f), dim=-1)
        return holdings if keep_graph else holdings.detach()

    def forward(self, prices: torch.Tensor) -> torch.Tensor:
        """Holdings [paths, N, 2] in (S, F) from the price paths [paths, N + 1, 2]."""
        keep_graph = torch.is_grad_enabled()
        chunks = [prices] if keep_graph else prices.split(self.EVAL_CHUNK)
        return torch.cat([self._holdings(chunk, keep_graph) for chunk in chunks])
