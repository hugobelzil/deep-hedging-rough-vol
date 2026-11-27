import torch
from torch import nn

#architecture for each NN - will have 1 per trading/hedging day
class SemiRecurrentCell(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(4, 12),
            nn.ReLU(),
            nn.Linear(12, 12),
            nn.ReLU(),
            nn.Linear(12, 2),
        )

    def forward(self, x):
        hedge = self.linear_relu_stack(x)
        return hedge

class SemiRecurrentNN(nn.Module):
    def __init__(self, N, K, log_moneyness, log_forward_var):
        super().__init__()
        self.K = K
        self.log_moneyness = log_moneyness
        self.log_forward_var = log_forward_var
        self.linears = nn.ModuleList([SemiRecurrentCell() for _ in range(N)])

    #input x is 3d vector with values [path_number, day, data features]
    def forward(self, x):
      N = x.shape[1]
      result = []
      F0 = x[:, 0, 1]
      for i in range(N):
        data = x[:, i, :].clone()
        if self.log_moneyness:
            data[:, 0] = torch.log(data[:, 0] / self.K)
        if self.log_forward_var:
            data[:, 1] = torch.log(data[:, 1] / F0)
        if i == 0:
          prev_hedge = data.new_zeros(data.shape[0], 2)
        else:
          prev_hedge = result[-1]
        data = torch.cat((data, prev_hedge), dim = 1)
        hedge = self.linears[i](data)
        result.append(hedge)
      return torch.stack(result, dim = 1)

#architecture for each NN - will have 1 per trading/hedging day
class FullyRecurrentCell(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(4, 12),
            nn.ReLU(),
            nn.Linear(12, 12),
            nn.ReLU(),
            nn.Linear(12, 4),
        )

    def forward(self, x, last_hidden):
        inputs = torch.cat((x, last_hidden), 1)
        output = self.linear_relu_stack(inputs)
        hedge = output[:, :2]
        hidden = output[:, 2:]
        return hedge, hidden
    
class FullyRecurrentNN(nn.Module):
    def __init__(self, N, K, log_moneyness, log_forward_var):
        super().__init__()
        self.K = K
        self.log_moneyness = log_moneyness
        self.log_forward_var = log_forward_var
        self.linears = nn.ModuleList([FullyRecurrentCell() for _ in range(N)])

    #input x is 3d vector with values [path_number, day, data features]
    def forward(self, x):
      N = x.shape[1]
      hedges = []
      hidden = x.new_zeros(x.shape[0], 2)
      F0 = x[:, 0, 1]
      for i in range(N):
        data = x[:, i, :].clone()
        if self.log_moneyness:
            data[:, 0] = torch.log(data[:, 0] / self.K)
        if self.log_forward_var:
            data[:, 1] = torch.log(data[:, 1] / F0)
        hedge, hidden = self.linears[i](data, hidden)
        hedges.append(hedge)
      return torch.stack(hedges, dim = 1)