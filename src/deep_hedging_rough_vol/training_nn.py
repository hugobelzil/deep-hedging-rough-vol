import torch
import numpy as np
import csv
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


def train_loop(epochs, model, optimizer, batch_size, loss_fn, p0, K, train_data, validation_data, checkpoint_dir):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_file = checkpoint_dir / "history.csv"

    with open(history_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_MSE", "val_MSE"])
    best_val_mse = float("inf")
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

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
            train_loss_sum += loss.item() * len(batch_indices)
            train_count += len(batch_indices)
        train_loss = train_loss_sum / train_count
        # Validation at the end of each epoch
        model.eval()
        validation_loss_sum = 0.0

        with torch.no_grad():
            for start in range(0, len(validation_data), batch_size):
                batch_indices = np.arange(start, min(start + batch_size, len(validation_data)))
                features, prices = get_batch(validation_data, batch_indices)
                weights = model(features)
                loss = loss_fn(p0, weights, prices, K)
                validation_loss_sum += loss.item() * len(batch_indices)

        validation_mse = validation_loss_sum / len(validation_data)
        if validation_mse < best_val_mse:
            best_val_mse = validation_mse
            best_epoch = epoch + 1

            torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": best_epoch,
                        "best_val_loss": best_val_mse,
                    },
                    checkpoint_dir / "best.pt",
                )
        torch.save(
                {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_mse,
                "last_val_loss": validation_mse,
                },
                checkpoint_dir / "last.pt",
            )
        with open(history_file, "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([epoch + 1, train_loss, validation_mse])

        print(
            f"Epoch {epoch + 1}/{epochs}: "
            f"train MSE = {train_loss:.6f}, "
            f"validation MSE = {validation_mse:.6f}"
        )
    return {
        "best_epoch": best_epoch,
        "best_val_MSE": best_val_mse,
        "last_val_MSE": validation_mse,
    }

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

def test_pnl(model, test_data, batch_size, p0, K):
    model.eval()
    all_pnls = []

    with torch.no_grad():
        for start in range(0, len(test_data), batch_size):
            batch_indices = np.arange(
                start, min(start + batch_size, len(test_data))
            )

            features, prices = get_batch(test_data, batch_indices)

            # Predict hedge positions
            weights = model(features)

            # Calculate gains from both hedging instruments
            price_changes = torch.diff(prices[:, :, :2], dim=1)
            daily_profits = weights * price_changes
            total_hedging_pnl = torch.sum(daily_profits, dim=(1, 2))

            # Calculate the terminal option payoff
            S_T = prices[:, -1, 0]
            payoff = torch.nn.functional.relu(S_T - K)

            # Final hedging P&L for each simulated path
            pnl = p0 - payoff + total_hedging_pnl

            all_pnls.append(pnl.cpu().numpy())

    return np.concatenate(all_pnls)
