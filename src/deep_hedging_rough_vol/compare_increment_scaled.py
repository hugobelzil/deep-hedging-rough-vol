
import numpy as np
import pandas as pd
from pathlib import Path

data_dir = Path("private_data")

market = np.load(data_dir / "real_market_prices.npy")
train = np.load(data_dir / "real_train.npz")

N = 30

start_idx = train["start_idx"]

indices = start_idx[:, None] + np.arange(N + 1)

S = market[indices, 0]
VX = market[indices, 1]

# Daily increments
dS = np.diff(S, axis=1)
dVX_raw = np.diff(VX, axis=1)
dVX_norm = np.diff(VX / VX[:, :1], axis=1)

def statistics(x):
    return {
        "Mean": np.mean(x),
        "Std": np.std(x),
        "Mean absolute": np.mean(np.abs(x)),
        "Min": np.min(x),
        "Max": np.max(x),
        "RMS": np.sqrt(np.mean(x**2)),
    }

results = pd.DataFrame({
    "SPX": statistics(dS),
    "Raw VX": statistics(dVX_raw),
    "Normalised VX": statistics(dVX_norm),
}).T

print(results.to_string())

print("\nRatios of RMS increments:")
print("SPX / Raw VX:", 
      np.sqrt(np.mean(dS**2)) /
      np.sqrt(np.mean(dVX_raw**2)))

print("SPX / Normalised VX:", 
      np.sqrt(np.mean(dS**2)) /
      np.sqrt(np.mean(dVX_norm**2)))
