# Deep Hedging under Rough Volatility (replication + extension)

**Authors:** Adam Banzragch-Meguellati, Hugo Belzil, and Lucy Mehandjieva.

This repository studies neural-network hedging strategies under rough volatility, building on [Deep Hedging under Rough Volatility](papers/DeepHedgingUnderRoughVol.pdf). It compares recurrent networks and shared-cell and stacked LSTMs in the rough Bergomi model, with a focus on hedging errors, PnL distributions, and tail losses.

## Repository organization

- [src/deep_hedging_rough_vol/](src/deep_hedging_rough_vol/): simulation, pricing, and training code for the sRNN and fRNN architectures, and the empirical extension. We provide a python package with a CLI that enables the execution of the theoretical models for sRNN and fRNN as well as the empirical model. The `LSTMs/` folder contains the LSTM implementations, runner, tests, and saved runs
- [notebooks/](notebooks/): model experiments and comparisons; `pnl_analysis/` contains the PnL and tail-risk analysis notebooks
- [results/](results/): saved experiment outputs, including NN checkpoints, metrics, and figures
- [papers/](papers/): reference paper that we replicate

Generated training/test datasets and market data as well as the results from empirical experiments are kept locally and are not included in the repository.
