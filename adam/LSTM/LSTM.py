"""LSTM
"""

import torch
from torch import nn


class LSTMHedger(nn.Module):
    def __init__(self, hidden_sizes, head_sizes, activation):
        super().__init__()
        widths = [3] + list(hidden_sizes)
        self.cells = nn.ModuleList(nn.LSTMCell(input_size=a, hidden_size=b)
                                   for a, b in zip(widths[:-1], widths[1:]))
        layers, width = [], widths[-1]
        for size in head_sizes:
            layers += [nn.Linear(width, size), getattr(nn, activation)()]
            width = size
        layers.append(nn.Linear(width, 2))
        self.hidden_to_hedge = nn.Sequential(*layers)

    def forward(self, x):
        batch, N, _ = x.shape
        tau = (1.0 - torch.arange(N, dtype=x.dtype, device=x.device) / N).expand(batch, N)
        inputs = torch.cat((x, tau[..., None]), dim=-1)
        states = [(x.new_zeros(batch, cell.hidden_size), x.new_zeros(batch, cell.hidden_size))
                  for cell in self.cells]
        holdings = []
        for k in range(N):
            h = inputs[:, k]
            for i, cell in enumerate(self.cells):
                states[i] = cell(h, states[i])
                h = states[i][0]
            holdings.append(self.hidden_to_hedge(h))
        return torch.stack(holdings, dim=1)
