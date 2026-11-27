import numpy as np
import torch
from torch import nn

import config

# Scaling forward variance output via black-scholes vega
S_F = float(config.S0 * np.sqrt(config.T) / np.sqrt(2 * np.pi) / (2 * np.sqrt(config.V0)))
OUTPUT_SCALE = (1.0, S_F)


class ScaledHedger(nn.Module):
    """Wraps a hedging network: prices -> (log S_k/K, log F_k) -> network -> scaled holdings.

    The inputs are log-moneyness and log forward variance, unscaled. The network outputs are
    multiplied by OUTPUT_SCALE to give the holdings (shares of S, units of F). Only prices at t_k
    enter the holding at t_k.
    """

    def __init__(self, network: nn.Module, strike: float = config.K,
                 output_scale: tuple = OUTPUT_SCALE):
        super().__init__()
        self.network = network
        self.strike = float(strike)
        self.register_buffer("output_scale", torch.tensor(output_scale, dtype=torch.float32),
                             persistent=False)

    def scaled_prices(self, prices: torch.Tensor) -> torch.Tensor:
        spot, variance = prices[:, :-1, 0], prices[:, :-1, 1]
        return torch.stack((torch.log(spot / self.strike), torch.log(variance)), dim=-1)

    def forward(self, prices: torch.Tensor) -> torch.Tensor:
        return self.network(self.scaled_prices(prices)) * self.output_scale
