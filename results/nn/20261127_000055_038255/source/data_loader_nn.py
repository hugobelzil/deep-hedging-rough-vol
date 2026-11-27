import numpy as np
import torch


def load_data(file_path):
    data = np.load(file_path, mmap_mode="r")
    if data.ndim != 3 or data.shape[2] < 2:
        raise ValueError("Expected (n_paths, N+1, 2 or 3)")
    return data


def get_batch(data, indices):
    batch = np.asarray(data[indices, :, :2]).copy()
    prices = torch.tensor(batch, dtype=torch.float32)
    features = prices[:, :-1, :]
    return features, prices