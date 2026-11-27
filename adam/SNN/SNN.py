import torch
from torch import nn


# one feed-forward MLP for every date, told the date through tau_k = 1 - k/N = (T - t_k)/T
class SharedNN(nn.Module):
    def __init__(self, hidden_sizes, activation):
        super().__init__()
        # inputs (tau_k, log-moneyness, log forward variance)
        layers, width = [], 3
        for size in hidden_sizes:
            layers += [nn.Linear(width, size), getattr(nn, activation)()]
            width = size
        layers.append(nn.Linear(width, 2))
        self.cell = nn.Sequential(*layers)

    # input x is 3d vector with values [path_number, day, data features]
    def forward(self, x):
        batch, N, _ = x.shape
        tau = (1.0 - torch.arange(N, dtype=x.dtype, device=x.device) / N).expand(batch, N)
        return self.cell(torch.cat((tau[..., None], x), dim=-1))   # every date at once
