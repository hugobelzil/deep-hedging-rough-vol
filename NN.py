import torch
from torch import nn

#architecture for each NN - will have 1 per trading/hedging day
class NeuralNetwork(nn.Module):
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
        logits = self.linear_relu_stack(x)
        return logits

class MyModule(nn.Module):
    def __init__(self, N) -> None:
        super().__init__()
        self.linears = nn.ModuleList([NeuralNetwork() for _ in range(N)])

    #input x is 3d vector with values [path_number, day, data features]
    def forward(self, x):
      N = x.shape[1]
      result = []
      for i in range(N):
        data = x[:, i, :]
        if i == 0:
          prev_hedge = data.new_zeros(data.shape[0], 2)
        else:
          prev_hedge = result[-1]
        data = torch.cat((data, prev_hedge), dim = 1)
        hedge = self.linears[i](data)
        result.append(hedge)
      return torch.stack(result, dim = 1)