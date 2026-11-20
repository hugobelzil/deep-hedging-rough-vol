# N=60, H=0.05 experiments

Run the three notebooks with this folder as their working directory and the
`rough-vol` kernel. They use the existing shared LSTM, input-augmented shared
LSTM, and fRNN implementations.

All three read the same local `train.npy`, `test.npy`, and `pricing.json`.
The 100,000 training-file paths are split into 90,000 training and 10,000
validation paths; the separate test file contains 100,000 held-out paths.
Each raw path has shape `(61, 3)`, with columns for spot, forward variance,
and normalized time to maturity. Both LSTMs use all three input features;
the fRNN uses the first 60 dates and the first two features.

The maturity stays at `30/365` years; `N=60` changes the number of trading
intervals. Other market parameters remain `S0=K=100`, `V0=0.235**2`,
`nu=1.9`, `rho=-0.7`, and forward-variance maturity `45/365`.
The exponent is `alpha=H-0.5=-0.45`.

Training settings match the earlier notebooks: 75 epochs, Adam with learning
rate `1e-3`, batch size 2,048, and forward-variance output scaling by 100.
The LSTMs have hidden size 32; the fRNN keeps its original date-specific
`4 -> 12 -> 12 -> 4` networks and two-dimensional recurrent state.
The new notebooks reset NumPy and Torch seeds to 42 before training.
Final-epoch checkpoints and loss histories are written under this folder's
`checkpoints/` directory, with `alpha_-0.45` in the filenames.

`generate_paths.py` generated the local data using the existing simulator:
FFT hybrid rough paths, Euler-Maruyama stock paths, and log-Euler forward
variance. The train, test, and pricing seeds are 42, 43, and 44 respectively.
`pricing.json` contains the common premium estimated on 1,000,000 new paths;
`dataset_metadata.json` records parameters, data checks, and file hashes.

To regenerate, first move the existing generated files out of this folder,
then run from the repository root:

```powershell
python -B "LSTMs/notebooks/N=60 H=0.05/generate_paths.py"
```

Generation refuses to overwrite existing data or pricing files. Arrays and
checkpoints are ignored by Git. The notebooks are saved with cleared outputs;
full training is left for the notebook runs.
