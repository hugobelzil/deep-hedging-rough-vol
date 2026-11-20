"""Generate the shared datasets and call premium for this experiment."""

from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "data/simulated"))

from simulated_data import (
    fractional_BM_paths_FFT,
    rough_vol_process,
    stock_price_process,
    forward_variance_paths,
)
from p0 import p0_MC


N = 60
H = 0.05
S0 = 100.0
STRIKE = 100.0
T = 30 / 365
T_FWD = 45 / 365
V0 = 0.235**2
NU = 1.9
RHO = -0.7
BATCH_SIZE = 10_000
MC_PATHS = 1_000_000


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_split(split, n_paths, seed):
    np.random.seed(seed)
    path = EXPERIMENT_DIR / f"{split}.npy"
    paths = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float64, shape=(n_paths, N + 1, 3)
    )
    alpha = H - 0.5
    ttm = np.linspace(1.0, 0.0, N + 1)
    minima = np.full(2, np.inf)
    maxima = np.full(2, -np.inf)
    started = time.perf_counter()

    for start in range(0, n_paths, BATCH_SIZE):
        count = min(BATCH_SIZE, n_paths - start)
        y, dw = fractional_BM_paths_FFT(alpha, T, N, n_paths=count)
        variance = rough_vol_process(alpha, T, N, V0, NU, y, dw)
        spot = stock_price_process(S0, T, N, RHO, variance, dw)
        forward_var = forward_variance_paths(alpha, T, N, V0, NU, T_FWD, dw)
        batch = np.stack((spot, forward_var, np.broadcast_to(ttm, spot.shape)), axis=-1)

        if not np.isfinite(batch).all():
            raise FloatingPointError(f"Nonfinite paths in {split}, batch starting at {start}.")
        if not (batch[..., :2] > 0).all():
            raise ValueError(f"Nonpositive asset values in {split}, batch starting at {start}.")

        paths[start:start + count] = batch
        minima = np.minimum(minima, batch[..., :2].min(axis=(0, 1)))
        maxima = np.maximum(maxima, batch[..., :2].max(axis=(0, 1)))
        print(f"{split}: {start + count:,}/{n_paths:,} paths", flush=True)

    paths.flush()
    del paths
    return {
        "file": path.name,
        "shape": [n_paths, N + 1, 3],
        "dtype": "float64",
        "seed": seed,
        "batch_size": BATCH_SIZE,
        "minimum_spot": float(minima[0]),
        "minimum_forward_variance": float(minima[1]),
        "maximum_spot": float(maxima[0]),
        "maximum_forward_variance": float(maxima[1]),
        "sha256": file_hash(path),
        "seconds": time.perf_counter() - started,
    }


def main():
    # Keep generated data intact unless the existing files are removed explicitly.
    outputs = [EXPERIMENT_DIR / name for name in ("train.npy", "test.npy", "pricing.json", "dataset_metadata.json")]
    existing = [path.name for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Experiment outputs already exist: {', '.join(existing)}")

    parameters = {
        "N": N, "H": H, "alpha": H - 0.5,
        "S0": S0, "strike": STRIKE, "T": T, "T_fwd": T_FWD,
        "V0": V0, "nu": NU, "rho": RHO,
    }
    datasets = {
        "train": generate_split("train", 100_000, seed=42),
        "test": generate_split("test", 100_000, seed=43),
    }

    print(f"Estimating the common call premium with {MC_PATHS:,} new paths...", flush=True)
    np.random.seed(44)
    option_price = p0_MC(
        M=MC_PATHS, K=STRIKE, batch_size=2_000,
        S0=S0, T=T, N=N, H=H, V0=V0, nu=NU, rho=RHO,
    )
    pricing = {
        "option_price": option_price,
        "paths": MC_PATHS,
        "batch_size": 2_000,
        "seed": 44,
        "parameters": parameters,
        "pricing_function": "data/simulated/p0.py:p0_MC",
    }
    metadata = {
        "parameters": parameters,
        "columns": ["stock price", "forward variance", "normalized TTM/T"],
        "rough_path_method": "fractional_BM_paths_FFT",
        "stock_scheme": "Euler-Maruyama",
        "forward_variance_scheme": "log-Euler",
        "training_paths": 90_000,
        "validation_paths": 10_000,
        "datasets": datasets,
        "simulator_sha256": file_hash(PROJECT_ROOT / "data/simulated/simulated_data.py"),
        "generator_sha256": file_hash(Path(__file__)),
        "numpy_version": np.__version__,
    }
    (EXPERIMENT_DIR / "pricing.json").write_text(json.dumps(pricing, indent=2) + "\n", encoding="utf-8")
    (EXPERIMENT_DIR / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Common call premium: {option_price:.9f}", flush=True)
    print("Saved train.npy, test.npy, pricing.json, and dataset_metadata.json.", flush=True)


if __name__ == "__main__":
    main()
