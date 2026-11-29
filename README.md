# Deep Hedging under Rough Volatility

**Authors:** Adam Banzragch-Meguellati, Hugo Belzil, and Lucy Mehandjieva.

This repository studies neural-network hedging strategies under rough volatility, building on [Deep Hedging under Rough Volatility](papers/DeepHedgingUnderRoughVol.pdf). It compares recurrent networks and shared-cell and stacked LSTMs in the rough Bergomi model, with a focus on hedging errors, PnL distributions, and tail losses.

## Repository organization

- [src/deep_hedging_rough_vol/](src/deep_hedging_rough_vol/): simulation, pricing, and training code. The `LSTMs/` folder contains the LSTM implementations, runner, tests, and saved runs.
- [notebooks/](notebooks/): model experiments and comparisons; `pnl_analysis/` contains the PnL and tail-risk analysis notebooks.
- [results/](results/): saved experiment outputs, including NN checkpoints, metrics, and figures.
- [papers/](papers/): reference literature.

Generated training/test datasets and private market data are kept locally and are not included in the repository.

## Installation

Install the local package:

```bash
pip install -e .
```

Include notebook dependencies:

```bash
pip install -e ".[notebooks]"
```

## Running experiments

NN experiments:

```bash
deep-hedging-nn
```

LSTM experiments (configure the settings in `LSTMs/runner.py` first):

```bash
python -m deep_hedging_rough_vol.LSTMs.runner
```
