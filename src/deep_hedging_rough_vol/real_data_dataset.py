
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

class RealHedgingDataset(Dataset):
    def __init__(self, split="train", N=30, data_dir=None):

        if data_dir is None:
            data_dir = Path(__file__).resolve().parents[2] / "private_data"
        else:
            data_dir = Path(data_dir)

        # Load the selected dataset
        data = np.load(data_dir / f"real_{split}.npz")

        self.start_idx = data["start_idx"]
        self.C0 = data["C0"]
        self.CT = data["CT"]
        self.strike = data["strike"]

        # Load the historical market prices once
        self.market = np.load(
            data_dir / "real_market_prices.npy",
            mmap_mode="r"
        )

        self.N = N

    def __len__(self):
        return len(self.start_idx)

    def __getitem__(self, i):
        start = int(self.start_idx[i])

        # Extract 31 observations for one episode
        prices = np.array(
            self.market[start:start + self.N + 1],
            dtype=np.float64,
            copy=True
        )

        S = prices[:, 0]
        VX = prices[:, 1]

        # Neural-network input features
        log_moneyness = np.log(S / self.strike[i])
        log_vx_relative = np.log(VX / VX[0])

        X = np.stack(
            [log_moneyness, log_vx_relative],
            axis=1
        ).astype(np.float32)

        # Price changes for the two hedging instruments
        dS = np.diff(S)

        # Scale the synthetic VIX futures hedge
        # by its value at the start of the episode
        dVX = np.diff(VX / VX[0])

        dH = np.stack(
            [dS, dVX],
            axis=1
        ).astype(np.float32)

        return {
            "X": torch.from_numpy(X),
            "dH": torch.from_numpy(dH),
            "C0": torch.tensor(self.C0[i], dtype=torch.float32),
            "CT": torch.tensor(self.CT[i], dtype=torch.float32),
        }
