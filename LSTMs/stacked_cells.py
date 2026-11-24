import torch
from torch import nn
import numpy as np


# ARCHITECTURE WITH INPUTS GOING BACK INSIDE THE HEDGE OUTPUT LAYER
# (INPUT-AUGMENTED = IA)

class StackedCells_LSTM(nn.Module):
    def __init__(self, hidden_size = 10, strike = 100, log_moneyness = True):
        super().__init__()
        self.cell1 = nn.LSTMCell(input_size = 3, hidden_size= hidden_size)
        self.cell2 = nn.LSTMCell(input_size = hidden_size, hidden_size = hidden_size)

        self.hidden_to_hedge = nn.Sequential(nn.Linear(hidden_size, 15, bias = True),
                                             nn.GELU(),
                                             nn.Linear(15, 2, bias = True))
        self.strike = strike
        self.log_moneyness = bool(log_moneyness)

        self.h0_1 = nn.Parameter(torch.zeros(1, hidden_size))
        self.c0_1 = nn.Parameter(torch.zeros(1, hidden_size))
        self.h0_2 = nn.Parameter(torch.zeros(1, hidden_size))
        self.c0_2 = nn.Parameter(torch.zeros(1, hidden_size))

    def forward(self, prices):
            """assuming the current structure : prices : [batch, N+1, 3]
                                                prices [..., 0] = spot
                                                prices[..., 1] = forward variance 
            and returns : holdings [batch, N, 2]"""
    
            batch_size, n_dates, _ = prices.shape
            #h = prices.new_zeros(batch_size, self.cell.hidden_size) non traiable => h0 =c0 = 0
            #c = prices.new_zeros(batch_size, self.cell.hidden_size)
    
            h1 = self.h0_1.expand(batch_size, -1)
            c1 = self.c0_1.expand(batch_size, -1)
            h2 = self.h0_2.expand(batch_size, -1)
            c2 = self.c0_2.expand(batch_size, -1)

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
                h1, c1 = self.cell1(inputs[:, k, :], (h1, c1))
                h2, c2 = self.cell2(h1, (h2, c2))
                x = self.hidden_to_hedge(h2)
                holdings.append(x)
    
            return torch.stack(holdings, dim=1) # [batch, N, 2]

class IA_LSTMHedger(nn.Module):
    def __init__(self, hidden_size = 32, strike = 100, log_moneyness = True):
        super().__init__()
        self.cell = nn.LSTMCell(input_size=3, hidden_size=hidden_size)
        self.hidden_to_hedge1 = nn.Linear(hidden_size + 3, 15, bias=True)
        self.hidden_to_hedge2 = nn.Linear(15, 15, bias=True)
        self.hidden_to_hedge3 = nn.Linear(15, 2, bias=True)
        self.strike = strike
        self.log_moneyness = bool(log_moneyness) # forces true/false ?

        self.h0 = nn.Parameter(torch.zeros(1, hidden_size))
        self.c0 = nn.Parameter(torch.zeros(1, hidden_size))
    def forward(self, prices):
        """assuming the current structure : prices : [batch, N+1, 3]
                                            prices [..., 0] = spot
                                            prices[..., 1] = forward variance 
        and returns : holdings [batch, N, 2]"""

        batch_size, n_dates, _ = prices.shape
        #h = prices.new_zeros(batch_size, self.cell.hidden_size) non traiable => h0 =c0 = 0
        #c = prices.new_zeros(batch_size, self.cell.hidden_size)

        h = self.h0.expand(batch_size, -1)
        c = self.c0.expand(batch_size, -1)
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
            h, c = self.cell(inputs[:, k, :], (h, c))
            x = torch.hstack((h, inputs[:, k, :]))
            x = self.hidden_to_hedge1(x)
            x = nn.functional.gelu(x)
            x = self.hidden_to_hedge2(x)
            x = nn.functional.gelu(x)
            x = self.hidden_to_hedge3(x)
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

def hedging_loss_vega_scaled(model, prices, strike, option_price, S0, V0, T):
    """ Quadratic hedging objective from the paper,
    with forward variance holdings scaled by a Black-Scholes-inspired factor."""
    holdings = model(prices)
    factor = np.sqrt(T) * S0
    factor /= 2*np.sqrt(2 * np.pi * V0)
    holdings = holdings * holdings.new_tensor([1.0, factor])

    price_changes = (prices[:, 1:, :2] - prices[:, :-1, :2])
    trading_gain = (holdings * price_changes).sum(dim=(1,2))
    payoff = torch.clamp(prices[:, -1, 0] - strike, min = 0.0) 

    pnl = option_price + trading_gain - payoff
    return pnl.square().mean()

