import torch
from data_loader import generate_batch

# loss function
# weights has shape [batch_size, N, 2]
# prices shape [batch_size, N+1, 2]
def loss_function(p0: float, weights: torch.Tensor, prices: torch.Tensor, K: float):
    price_changes = torch.diff(prices[:, :, :2], dim=1)
    daily_profits = weights * price_changes
    total_hedging_pnl = torch.sum(daily_profits, dim=(1, 2))
    S_T = prices[:, -1, 0]
    Z = torch.nn.functional.relu(S_T - K)
    final_portfolio_value = -Z + p0 + total_hedging_pnl
    loss = torch.mean(final_portfolio_value ** 2)
    return loss


def train_loop(epochs, model, optimizer, batch_size, loss_fn, p0, K, alpha, T, N, T_fwrd, S0, V0, nu, rho):
    model.train()
    for epoch in range(epochs):
        features, prices = generate_batch(batch_size, alpha, T, N, T_fwrd, S0, V0, nu, rho)
        # Compute prediction and loss
        weights = model(features)
        loss = loss_fn(p0, weights, prices, K)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


def test_loop(model, loss_fn, test_size: int, alpha: float, T, N, T_fwrd, S0, V0, nu, rho, p0, K):
    model.eval()
    test_loss = 0
    with torch.no_grad():
        features, prices = generate_batch(test_size, alpha, T, N, T_fwrd, S0, V0, nu, rho)
        weights = model(features)
        test_loss += loss_fn(p0, weights, prices, K).item()
    print(f"Avg loss: {test_loss:>8f} \n")