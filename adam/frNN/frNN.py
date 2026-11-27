import torch
from torch import nn

#architecture for each NN - will have 1 per trading/hedging day
class FullyRecurrentCell(nn.Module):
    def __init__(self, hidden_sizes, activation, state_size):
        super().__init__()
        layers, width = [], 2 + state_size
        for size in hidden_sizes:
            layers += [nn.Linear(width, size), getattr(nn, activation)()]
            width = size
        layers.append(nn.Linear(width, 2 + state_size))
        self.linear_relu_stack = nn.Sequential(*layers)

    def forward(self, x, last_hidden):
        inputs = torch.cat((x, last_hidden), 1)
        output = self.linear_relu_stack(inputs)
        hedge = output[:, :2]
        hidden = output[:, 2:]
        return hedge, hidden

class FullyRecurrentNN(nn.Module):
    def __init__(self, N, hidden_sizes, activation, state_size):
        super().__init__()
        self.state_size = state_size
        self.linears = nn.ModuleList([FullyRecurrentCell(hidden_sizes, activation, state_size) for _ in range(N)])

    #input x is 3d vector with values [path_number, day, data features]
    def forward(self, x):
      N = x.shape[1]
      hedges = []
      hidden = x.new_zeros(x.shape[0], self.state_size)
      for i in range(N):
        data = x[:, i, :]
        hedge, hidden = self.linears[i](data, hidden)
        hedges.append(hedge)
      return torch.stack(hedges, dim = 1)
