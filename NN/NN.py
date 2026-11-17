"""Lucy's recurrent hedgers, with log-relative forward variance for the fRNN.

Fetched from hugobelzil/deep-hedging-rough-vol, branch lucy:
    NN.py and training_nn.py at commit 616846aaab33d6a51c90f8b931fe0d40a98bb24a.
The cell architecture and original loss_function are preserved. Only the
FullyRecurrentNN input preparation and its input-shape check are adapted.
Input: [batch, N, 2] raw spot/forward variance, excluding maturity and TTM.
Output: [batch, N, 2] raw hedge outputs. The scaled loss interprets the second
output as lots of 100 forward-variance units, matching the LSTM experiment.
SemiRecurrentNN is included unchanged from the source and is not used here.
"""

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
    def __init__(self, N, K, log_moneyness):
        super().__init__()
        self.K = K
        self.log_moneyness = log_moneyness
        self.linears = nn.ModuleList([SemiRecurrentCell() for _ in range(N)])

    #input x is 3d vector with values [path_number, day, data features]
    def forward(self, x):
      N = x.shape[1]
      result = []
      for i in range(N):
        data = x[:, i, :]
        if self.log_moneyness:
          data = data.clone()
          data[:, 0] = torch.log(data[:, 0] / self.K)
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
    def __init__(self, N, K, log_moneyness):
        super().__init__()
        self.K = K
        self.log_moneyness = log_moneyness
        self.linears = nn.ModuleList([FullyRecurrentCell() for _ in range(N)])

    #input x is 3d vector with values [path_number, day, data features]
    def forward(self, x):
      if x.ndim != 3 or x.shape[1] != len(self.linears) or x.shape[2] != 2:
        raise ValueError("Expected [batch, N, 2] features, excluding maturity and TTM.")
      N = x.shape[1]
      hedges = []
      hidden = x.new_zeros(x.shape[0], 2)
      for i in range(N):
        data = x[:, i, :].clone()
        if self.log_moneyness:
          data[:, 0] = torch.log(data[:, 0] / self.K)
        # Match the LSTM's log(F_t/F_0); F_0 is constant in the shared dataset.
        data[:, 1] = torch.log(data[:, 1] / x[0, 0, 1])
        hedge, hidden = self.linears[i](data, hidden)
        hedges.append(hedge)
      return torch.stack(hedges, dim = 1)


SOURCE_COMMIT = "616846aaab33d6a51c90f8b931fe0d40a98bb24a"

# Original quadratic P&L loss from training_nn.py (unchanged).
def loss_function(p0: float, weights: torch.Tensor, prices: torch.Tensor, K: float):
    price_changes = torch.diff(prices[:, :, :2], dim=1)
    daily_profits = weights * price_changes
    total_hedging_pnl = torch.sum(daily_profits, dim=(1, 2))
    S_T = prices[:, -1, 0]
    Z = torch.nn.functional.relu(S_T - K)
    final_portfolio_value = -Z + p0 + total_hedging_pnl
    loss = torch.mean(final_portfolio_value ** 2)
    return loss


def loss_function_scaled(p0: float, weights: torch.Tensor, prices: torch.Tensor, K: float):
    """Apply the LSTM's forward-variance output scale to Lucy's original loss.

    prices remain in raw asset units; weights are the raw fRNN outputs.
    new_tensor keeps the scale on the weights' device and in their dtype.
    """
    scaled_weights = weights * weights.new_tensor([1.0, 100.0])
    return loss_function(p0, scaled_weights, prices, K)
