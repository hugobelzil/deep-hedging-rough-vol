from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from deep_hedging_rough_vol.NN import SemiRecurrentNN, FullyRecurrentNN

N, K, BATCH_SIZE = 30, 1.0, 1024
VX_SCALE = 473.5747112058592

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DATA = ROOT / 'private_data'
CHECKPOINTS = ROOT / 'empirical_checkpoints_scaled'
OUTPUT = ROOT / 'empirical_hedge_analysis_check'
OUTPUT.mkdir(parents=True, exist_ok=False)

market = np.load(DATA / 'real_market_prices.npy')
train = np.load(DATA / 'real_train.npz')
test = np.load(DATA / 'real_test.npz')

print('Training episodes:', len(train['C0']),
      'Test episodes:', len(test['C0']))


# 1. Reconstruct the original model inputs and instrument increments.

class AnalysisDataset(Dataset):

    def __len__(self):
        return len(test['C0'])

    def __getitem__(self, i):
        start = int(test['start_idx'][i])
        path = market[start:start + N + 1]

        S, VX = path[:, 0], path[:, 1]
        V = VX / VX[0]

        X = np.column_stack([
            np.log(S / test['strike'][i]),
            np.log(V)
        ])

        dH = np.column_stack([
            np.diff(S),
            VX_SCALE * np.diff(V)
        ])

        return tuple(
            torch.tensor(v, dtype=torch.float32)
            for v in (X[:-1], dH, test['C0'][i], test['CT'][i])
        )


loader = DataLoader(
    AnalysisDataset(),
    batch_size=BATCH_SIZE,
    shuffle=False
)

pnl = {'Unhedged': test['C0'] - test['CT']}


# 2. Fit constant hedges on training episodes only, without an intercept.

def cumulative_changes(episodes):
    start = episodes['start_idx'].astype(int)
    end = start + N

    dS = market[end, 0] - market[start, 0]
    dV = VX_SCALE * (market[end, 1] / market[start, 1] - 1)

    return np.column_stack([dS, dV])


X_train = cumulative_changes(train)
X_test = cumulative_changes(test)

y_train = (
    train['CT'].astype(np.float64)
    - train['C0'].astype(np.float64)
)

a = np.linalg.lstsq(
    X_train[:, :1], y_train, rcond=None
)[0]

ab = np.linalg.lstsq(
    X_train, y_train, rcond=None
)[0]

pnl['Constant SPX'] = (
    pnl['Unhedged'] + X_test[:, :1] @ a
)

pnl['Constant SPX + VX'] = (
    pnl['Unhedged'] + X_test @ ab
)

print('Constant SPX:', a,
      'Constant SPX + VX:', ab)


# 3. Evaluate existing neural networks and retain SPX gains and holdings.

def evaluate(model_class, checkpoint):
    model = model_class(N, K, False, False).to(DEVICE)

    model.load_state_dict(
        torch.load(
            CHECKPOINTS / checkpoint,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    outcomes, spx_gains, positions = [], [], []

    with torch.inference_mode():
        for batch in loader:

            X, dH, C0, CT = (v.to(DEVICE) for v in batch)

            holdings = model(X)

            if holdings.shape != dH.shape:
                raise ValueError('Unexpected holdings shape')

            gains = holdings * dH

            spx = gains[:, :, 0].sum(dim=1)
            vx = gains[:, :, 1].sum(dim=1)

            outcomes.append(
                (C0 - CT + spx + vx).cpu().numpy()
            )

            spx_gains.append(spx.cpu().numpy())

            positions.append(
                holdings[:, :, 0].cpu().numpy()
            )

    return tuple(
        np.concatenate(v)
        for v in (outcomes, spx_gains, positions)
    )


models = {
    'sRNN': (SemiRecurrentNN, 'semi_recurrent_best.pt'),
    'fRNN': (FullyRecurrentNN, 'fully_recurrent_best.pt')
}

results = {
    name: evaluate(*args)
    for name, args in models.items()
}

for name, (outcomes, _, _) in results.items():
    pnl[name] = outcomes


# 4. Main results and reproduction check.

def mse(values):
    return np.mean(
        np.asarray(values, dtype=np.float64) ** 2
    )


expected = {
    'Unhedged': 23796.30416,
    'sRNN': 994.277037,
    'fRNN': 954.599518
}

for name, value in expected.items():
    if not np.isclose(mse(pnl[name]), value, rtol=0.001):
        raise RuntimeError(
            f'{name}: MSE mismatch; check data and checkpoints'
        )


summary = pd.DataFrame({
    name: {
        'Mean': np.mean(values.astype(np.float64)),
        'Std': np.std(values.astype(np.float64)),
        'MSE': mse(values),
        'RMSE': np.sqrt(mse(values)),
        'MSE reduction (%)': (
            100 * (1 - mse(values) / mse(pnl['Unhedged']))
        )
    }
    for name, values in pnl.items()
}).T

print('\nTest performance\n', summary.round(4).to_string())

summary.to_csv(OUTPUT / 'pnl_statistics.csv')

print(
    'fRNN advantage (%):',
    100 * (1 - mse(pnl['fRNN']) / mse(pnl['sRNN']))
)


# 5. Distribution of terminal hedging outcomes.

main_models = ['Unhedged', 'sRNN', 'fRNN']

# Common histogram bins based on pooled percentiles.
# The displayed range excludes extreme observations.
# All reported statistics use the full test sample.

combined = np.concatenate([
    pnl[name] for name in main_models
])

lower, upper = np.quantile(combined, [0.005, 0.995])

bins = np.linspace(lower, upper, 120)

fig, ax = plt.subplots(figsize=(10, 5))

for name in main_models:

    ax.hist(
        pnl[name],
        bins=bins,
        density=True,
        histtype='step',
        linewidth=1.8,
        label=name
    )

ax.axvline(
    0,
    color='gray',
    linestyle='--',
    linewidth=1
)

ax.set_xlabel('Terminal hedging outcome')
ax.set_ylabel('Density')
ax.set_title('Distribution of terminal hedging outcomes')
ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT / 'pnl_distributions.png',
    dpi=300,
    bbox_inches='tight'
)

fig.savefig(
    OUTPUT / 'pnl_distributions.svg',
    bbox_inches='tight'
)

plt.close(fig)


# 6. SPX holdings versus contemporaneous moneyness.

rng = np.random.default_rng(42)

idx = rng.choice(
    len(test['C0']),
    min(5000, len(test['C0'])),
    replace=False
)

path_idx = (
    test['start_idx'][idx, None]
    + np.arange(N)[None, :]
)

moneyness = (
    market[path_idx, 0]
    / test['strike'][idx, None]
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5),
    sharex=True,
    sharey=True
)

for ax, (name, (_, _, holdings)) in zip(axes, results.items()):

    hb = ax.hexbin(
        moneyness.ravel(),
        holdings[idx].ravel(),
        gridsize=60,
        bins='log',
        mincnt=1,
        cmap='viridis'
    )

    ax.axhline(0, color='gray', linestyle='--')
    ax.axhline(1, color='gray', linestyle='--')
    ax.axvline(1, color='gray', linestyle=':')

    ax.set(
        title=name,
        xlabel='Moneyness (S/K)',
        ylabel='SPX hedging position'
    )

    fig.colorbar(hb, ax=ax, label='Count')

fig.tight_layout()

fig.savefig(
    OUTPUT / 'spx_holdings_vs_moneyness.png',
    dpi=300,
    bbox_inches='tight'
)

fig.savefig(
    OUTPUT / 'spx_holdings_vs_moneyness.svg',
    bbox_inches='tight'
)

plt.close(fig)

print('Results saved to:', OUTPUT)
