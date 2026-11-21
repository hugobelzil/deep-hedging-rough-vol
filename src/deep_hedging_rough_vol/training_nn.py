import torch
import numpy as np
from deep_hedging_rough_vol.data_loader_nn import get_batch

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


def train_loop(epochs, model, optimizer, batch_size, loss_fn, p0, K, train_data):
    model.train()

    for epoch in range(epochs):
        # Shuffle the training paths at the start of each epoch
        indices = np.random.permutation(len(train_data))
        # Divide the shuffled paths into batches
        for start in range(0, len(train_data), batch_size):
            batch_indices = indices[start:start + batch_size]
            # Load and prepare one batch
            features, prices = get_batch(train_data, batch_indices)
            # Compute hedge positions and loss
            weights = model(features)
            loss = loss_fn(p0, weights, prices, K)
            # Update the network parameters
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def test_loop(model, loss_fn, test_data, batch_size, p0, K):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, len(test_data), batch_size):
            batch_indices = np.arange(start, min(start + batch_size, len(test_data)))
            features, prices = get_batch(test_data, batch_indices)
            weights = model(features)
            loss = loss_fn(p0, weights, prices, K)
            total_loss += loss.item() * len(batch_indices)
    test_loss = total_loss / len(test_data)
    print(f"Avg test loss: {test_loss:.6f}")
    return test_loss