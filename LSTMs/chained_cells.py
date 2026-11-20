import torch
from torch import nn

# ARCHITECTURE WITH INPUTS GOING BACK INSIDE THE HEDGE OUTPUT LAYER
# (INPUT-AUGMENTED = IA)

class Chained_IA_LSTMHedger(nn.Module):
    def __init__(self, N, hidden_size = 5, strike = 100, log_moneyness = True):
        super().__init__()
        self.cells = nn.ModuleList([nn.LSTMCell(input_size=3, hidden_size=hidden_size) for _ in range(N)])
        self.hidden_to_hedge1 = nn.Linear(hidden_size + 3, 15, bias=True)
        self.hidden_to_hedge2 = nn.Linear(15, 2, bias=True)
        self.strike = strike
        self.log_moneyness = bool(log_moneyness) # forces true/false ?

    def forward(self, prices):
        """assuming the current structure : prices : [batch, N+1, 3]
                                            prices [..., 0] = spot
                                            prices[..., 1] = forward variance 
        and returns : holdings [batch, N, 2]"""

        batch_size, n_dates, _ = prices.shape

        if n_dates - 1 != len(self.cells):
            raise ValueError("in forward() : Expected one cell per trading interval")

        h = prices.new_zeros(batch_size, self.cells[0].hidden_size)
        c = prices.new_zeros(batch_size, self.cells[0].hidden_size)

        spot = prices[:, :, 0]
        forward_var = prices[:, :, 1]
        ttm = prices[:, :, 2]

        # scaling : working in log-moneyness units
        if self.log_moneyness == True:
            spot = torch.log(spot / self.strike)

        # we use log(Theta_t/Theta_0) to nrormalize the input
        log_forward_var = torch.log(forward_var / forward_var[:, :1])
    
        inputs = torch.stack((spot, log_forward_var, ttm), dim=-1)

        holdings = []
        for k in range(n_dates - 1):
            h, c = self.cells[k](inputs[:, k, :], (h, c))
            x = torch.hstack((h, inputs[:, k, :]))
            x = self.hidden_to_hedge1(x)
            x = nn.functional.gelu(x)
            x = self.hidden_to_hedge2(x)
            holdings.append(x)

        return torch.stack(holdings, dim=1) # [batch, N, 2]


# CHAINED CELLS WITH A SEPARATE HEDGE MLP FOR EACH TRADING DATE

class Chained_IA_LSTMHedger_MultiHead(nn.Module):
    def __init__(self, N, hidden_size = 5, strike = 100, log_moneyness = True):
        super().__init__()
        self.cells = nn.ModuleList([nn.LSTMCell(input_size=3, hidden_size=hidden_size) for _ in range(N)])
        self.hidden_to_hedge1 = nn.ModuleList([nn.Linear(hidden_size + 3, 5, bias=True) for _ in range(N)])
        self.hidden_to_hedge2 = nn.ModuleList([nn.Linear(5, 2, bias=True) for _ in range(N)])
        self.strike = strike
        self.log_moneyness = bool(log_moneyness)

    def forward(self, prices):
        """assuming the current structure : prices : [batch, N+1, 3]
                                            prices [..., 0] = spot
                                            prices[..., 1] = forward variance
        and returns : holdings [batch, N, 2]"""

        batch_size, n_dates, _ = prices.shape

        if n_dates - 1 != len(self.cells):
            raise ValueError("in forward() : Expected one cell per trading interval")

        h = prices.new_zeros(batch_size, self.cells[0].hidden_size)
        c = prices.new_zeros(batch_size, self.cells[0].hidden_size)

        spot = prices[:, :, 0]
        forward_var = prices[:, :, 1]
        ttm = prices[:, :, 2]

        # scaling : working in log-moneyness units
        if self.log_moneyness == True:
            spot = torch.log(spot / self.strike)

        # we use log(Theta_t/Theta_0) to normalize the input
        log_forward_var = torch.log(forward_var / forward_var[:, :1])

        inputs = torch.stack((spot, log_forward_var, ttm), dim=-1)

        holdings = []
        for k in range(n_dates - 1):
            h, c = self.cells[k](inputs[:, k, :], (h, c))
            x = torch.hstack((h, inputs[:, k, :]))
            x = self.hidden_to_hedge1[k](x)
            x = nn.functional.gelu(x)
            x = self.hidden_to_hedge2[k](x)
            holdings.append(x)

        return torch.stack(holdings, dim=1) # [batch, N, 2]


def hedging_loss(model, prices, strike, option_price):
    """ Quadratic hedging objective from the paper """
    holdings = model(prices)                       # [batch, N, 2]
      # [batch, N, 2]
    price_changes = prices[:, 1:, :2] - prices[:, :-1, :2]
    trading_gain = (holdings * price_changes).sum(dim=(1, 2))
    payoff = torch.clamp(prices[:, -1, 0] - strike, min=0.0)

    pnl = option_price + trading_gain - payoff
    return pnl.square().mean()

def hedging_loss_scaled(model, prices, strike, option_price):
    """ Quadratic hedging objective from the paper,
    with units of forward variance asset  x100 to ease LSTM training"""
    holdings = model(prices)
    holdings = holdings * holdings.new_tensor([1.0, 100.0])

    price_changes = (prices[:, 1:, :2] - prices[:, :-1, :2])
    trading_gain = (holdings * price_changes).sum(dim=(1,2))
    payoff = torch.clamp(prices[:, -1, 0] - strike, min = 0.0) 

    pnl = option_price + trading_gain - payoff
    return pnl.square().mean()


