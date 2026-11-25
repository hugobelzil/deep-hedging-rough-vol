
import torch
from torch.utils.data import DataLoader

from deep_hedging_rough_vol.real_data_dataset import RealHedgingDataset


def empirical_hedging_loss(hedges, batch):
    """
    hedges: (batch_size, 30, 2)
        Two hedge positions at each of the 30 trading steps.

    batch["dH"]: (batch_size, 30, 2)
        SPX and synthetic VX proxy price changes.

    batch["C0"], batch["CT"]: (batch_size,)
        Initial and final SPX call midpoint prices.
    """

    dH = batch["dH"]
    C0 = batch["C0"]
    CT = batch["CT"]

    if hedges.shape != dH.shape:
        raise ValueError(
            f"Hedges shape {hedges.shape} "
            f"does not match price changes {dH.shape}"
        )

    # Two-instrument gain for each trading interval
    daily_gains = (hedges * dH).sum(dim=-1)

    # Total hedging gain over 30 intervals
    total_gain = daily_gains.sum(dim=1)

    # Short-call hedging P&L
    pnl = C0 - CT + total_gain

    # Quadratic terminal hedging loss
    return torch.mean(pnl ** 2)


def train_one_epoch(model, loader, optimizer, device):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        # Only the first 30 dates can be used
        # for the 30 hedge decisions.
        X = batch["X"][:, :-1, :]

        hedges = model(X)

        loss = empirical_hedging_loss(hedges, batch)

        loss.backward()
        optimizer.step()

        batch_size = X.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        X = batch["X"][:, :-1, :]
        hedges = model(X)

        loss = empirical_hedging_loss(hedges, batch)

        batch_size = X.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples

def create_dataloaders(batch_size=2048, data_dir=None):
    train_ds = RealHedgingDataset(split="train", data_dir=data_dir)
    val_ds = RealHedgingDataset(split="val", data_dir=data_dir)
    test_ds = RealHedgingDataset(split="test", data_dir=data_dir)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader
