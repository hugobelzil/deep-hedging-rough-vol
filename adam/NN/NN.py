import torch
from torch import nn

#architecture for each NN - will have 1 per trading/hedging day
class FeedForwardCell(nn.Module):
    def __init__(self, hidden_sizes, activation, input_size=2):
        super().__init__()
        layers, width = [], input_size
        for size in hidden_sizes:
            layers += [nn.Linear(width, size), getattr(nn, activation)()]
            width = size
        layers.append(nn.Linear(width, 2))
        self.linear_relu_stack = nn.Sequential(*layers)

    def forward(self, x):
        hedge = self.linear_relu_stack(x)
        return hedge

# one MLP per date, no recurrence: the holding at t_k depends only on the state at t_k
class FeedForwardNN(nn.Module):
    def __init__(self, N, hidden_sizes, activation):
        super().__init__()
        self.linears = nn.ModuleList([FeedForwardCell(hidden_sizes, activation) for _ in range(N)])

    #input x is 3d vector with values [path_number, day, data features]
    def forward(self, x):
      N = x.shape[1]
      return torch.stack([self.linears[i](x[:, i, :]) for i in range(N)], dim = 1)
