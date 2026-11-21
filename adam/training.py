"training stuff so all models use same file yay"


import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import config
import pricing
import simulation
from frNN.frNN import FullyRecurrentNN
from HELIX.HELIX import HelixHedger
from LSTM.LSTM import LSTMHedger
from NN.NN import FeedForwardNN
from scaling import ScaledHedger
from SNN.SNN import SharedNN

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIRS = dict(nn=ROOT / "NN" / "checkpoints", snn=ROOT / "SNN" / "checkpoints",
                       frnn=ROOT / "frNN" / "checkpoints", lstm=ROOT / "LSTM" / "checkpoints",
                       helix=ROOT / "HELIX" / "checkpoints")
SCHEDULES = ("constant", "cosine")

# Bump a model's version whenever its network code changes, so stale checkpoints are not reloaded.
# Version 1 is left out of the checkpoint hash, which keeps the checkpoints saved before versioning.
ARCHITECTURE_VERSIONS = dict(
    nn=2,        # 2: semi-recurrent, delta_k = F_k(I_k, delta_{k-1}); 1 had no delta_{k-1} input
    snn=1,
    frnn=1,
    lstm=1,
    helix=1,
)


def architecture(model: str) -> dict:
    if model == "nn":
        return dict(hidden_sizes=list(config.nn_hidden_sizes), activation=config.nn_activation)
    if model == "snn":
        return dict(hidden_sizes=list(config.snn_hidden_sizes), activation=config.snn_activation)
    if model == "frnn":
        return dict(hidden_sizes=list(config.frnn_hidden_sizes), activation=config.frnn_activation,
                    state_size=config.frnn_state_size)
    if model == "lstm":
        return dict(hidden_sizes=list(config.lstm_hidden_sizes), head_sizes=list(config.lstm_head_sizes),
                    activation=config.lstm_head_activation)
    if model == "helix":
        return dict(hidden_sizes=list(config.helix_hidden_sizes), activation=config.helix_activation,
                    n_rates=config.helix_n_rates)
    raise ValueError(f"model must be one of {sorted(CHECKPOINT_DIRS)}, got {model!r}.")


def build(values: dict, N: int) -> nn.Module:
    model = values["model"]
    if model == "helix":      # takes the raw price paths and returns holdings itself
        return HelixHedger(N, values["hidden_sizes"], values["activation"], values["n_rates"])
    if model == "nn":
        network = FeedForwardNN(N, values["hidden_sizes"], values["activation"])
    elif model == "snn":
        network = SharedNN(values["hidden_sizes"], values["activation"])
    elif model == "lstm":
        network = LSTMHedger(values["hidden_sizes"], values["head_sizes"], values["activation"])
    else:
        network = FullyRecurrentNN(N, values["hidden_sizes"], values["activation"], values["state_size"])
    return ScaledHedger(network)


def settings(model: str, **overrides) -> dict:
    values = dict(model=model, version=ARCHITECTURE_VERSIONS[model], **architecture(model),
                  epochs=config.epochs,
                  learning_rate=getattr(config, f"{model}_learning_rate"), schedule=config.schedule,
                  batch_size=config.batch_size, n_val=config.n_val,
                  n_train=config.n_train, seed=config.seeds[model])
    unknown = set(overrides) - set(values)
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    values.update({key: list(value) if isinstance(value, tuple) else value
                   for key, value in overrides.items()})
    if values["schedule"] not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {values['schedule']!r}.")
    return values


def checkpoint_path(H: float, N: int, values: dict) -> Path:
    hashed = {key: value for key, value in values.items()
              if not (key == "version" and value == 1)}
    digest = hashlib.sha1(json.dumps(hashed, sort_keys=True).encode()).hexdigest()[:8]
    return CHECKPOINT_DIRS[values["model"]] / f"{values['model']}_H{H:g}_N{N}_{digest}.pt"


def price_tensor(market: dict) -> torch.Tensor:
    return torch.from_numpy(np.stack((market["S"], market["F"]), axis=-1)).float()


def hedging_loss(model: nn.Module, prices: torch.Tensor, premium: float) -> torch.Tensor:
    gains = (model(prices) * (prices[:, 1:] - prices[:, :-1])).sum(dim=(1, 2))
    payoff = torch.clamp(prices[:, -1, 0] - config.K, min=0.0)
    return (premium + gains - payoff).square().mean()


def loss_over(model: nn.Module, prices: torch.Tensor, premium: float) -> float:
    with torch.no_grad():
        return hedging_loss(model, prices, premium).item()


def train(H: float, N: int, values: dict, print_every: int = 25) -> tuple:
    premium = pricing.premium(H, N)["price"]
    paths = price_tensor(simulation.simulate_market(H, N, values["n_train"] + values["n_val"],
                                                    config.seeds["train"]))
    train_paths, val_paths = paths[:values["n_train"]], paths[values["n_train"]:]

    torch.manual_seed(values["seed"])
    order = torch.Generator().manual_seed(values["seed"])
    model = build(values, N)
    optimizer = torch.optim.Adam(model.parameters(), lr=values["learning_rate"])
    n_batches = -(-len(train_paths) // values["batch_size"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, values["epochs"] * n_batches)
                 if values["schedule"] == "cosine" else None)

    history = dict(train_losses=[], val_losses=[])
    best_loss, best_state, start = float("inf"), None, time.perf_counter()
    for epoch in range(values["epochs"]):
        model.train()
        loss_sum = 0.0
        for batch in torch.randperm(len(train_paths), generator=order).split(values["batch_size"]):
            prices = train_paths[batch]
            optimizer.zero_grad()
            loss = hedging_loss(model, prices, premium)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            loss_sum += loss.item() * len(prices)

        model.eval()
        history["train_losses"].append(loss_sum / len(train_paths))
        history["val_losses"].append(loss_over(model, val_paths, premium))
        if history["val_losses"][-1] < best_loss:
            best_loss = history["val_losses"][-1]
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if print_every and ((epoch + 1) % print_every == 0 or epoch + 1 == values["epochs"]):
            print(f"  epoch {epoch + 1:03d}/{values['epochs']}: train = {history['train_losses'][-1]:.6f}, "
                  f"validation = {history['val_losses'][-1]:.6f} ({time.perf_counter() - start:.0f} s)",
                  flush=True)

    model.load_state_dict(best_state)
    model.eval()
    checkpoint = dict(settings=values, H=H, N=N, premium=premium, **history,
                      best_epoch=int(np.argmin(history["val_losses"])) + 1,
                      seconds=time.perf_counter() - start)
    return model, checkpoint


def get_or_train(model: str, H: float, N: int, retrain: bool = False, **overrides) -> tuple:
    values = settings(model, **overrides)
    path = checkpoint_path(H, N, values)
    if path.exists() and not retrain:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        trained = build(values, N)
        trained.load_state_dict(checkpoint.pop("model_state_dict"))
        trained.eval()
        return trained, checkpoint
    trained, checkpoint = train(H, N, values)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(checkpoint, model_state_dict=trained.state_dict()), path)
    return trained, checkpoint


def holdings(model: nn.Module, market: dict) -> np.ndarray:
    with torch.no_grad():
        return model(price_tensor(market)).numpy().astype(np.float64)

