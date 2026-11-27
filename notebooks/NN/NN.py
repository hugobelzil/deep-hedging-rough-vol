import torch
from torch import nn


# one MLP per trading date: (I_k, delta_{k-1}) in R^4 -> delta_k in R^2
class FeedForwardCell(nn.Module):
    def __init__(self, hidden_sizes, activation, input_size=4):
        super().__init__()
        layers, width = [], input_size
        for size in hidden_sizes:
            layers += [nn.Linear(width, size), getattr(nn, activation)()]
            width = size
        layers.append(nn.Linear(width, 2))
        self.linear_relu_stack = nn.Sequential(*layers)

    def forward(self, x, last_hedge):
        return self.linear_relu_stack(torch.cat((x, last_hedge), dim=-1))


# semi-recurrent NN of Buehler et al. / Horvath et al.: delta_k = F_k(I_k, delta_{k-1}), delta_{-1} = 0.
# The previous holdings are the only link between dates. They are fed back in network units
# (before ScaledHedger's fixed output scale), which is the same strategy class up to a fixed
# rescaling of each cell's first layer.
class FeedForwardNN(nn.Module):
    def __init__(self, N, hidden_sizes, activation):
        super().__init__()
        self.linears = nn.ModuleList([FeedForwardCell(hidden_sizes, activation) for _ in range(N)])

    # input x is 3d vector with values [path_number, day, data features]
    def forward(self, x):
        hedge = x.new_zeros(x.shape[0], 2)
        hedges = []
        for i in range(x.shape[1]):
            hedge = self.linears[i](x[:, i, :], hedge)
            hedges.append(hedge)
        return torch.stack(hedges, dim=1)
