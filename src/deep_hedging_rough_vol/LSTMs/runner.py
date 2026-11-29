#this file serves a runner to centralize the experiments between the differenct LSTM architectures
#and the possible confgiurations of HxN. For investigation tasks, notebooks were instead used

import csv
from datetime import datetime
import math
from pathlib import Path
import sys
import numpy as np
import torch

if __package__:
    from .shared_cell import LSTMHedger, IA_LSTMHedger, hedging_loss_scaled
    from .stacked_cells import StackedCells_LSTM, hedging_loss_vega_scaled
else:
    from shared_cell import LSTMHedger, IA_LSTMHedger, hedging_loss_scaled
    from stacked_cells import StackedCells_LSTM, hedging_loss_vega_scaled

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from deep_hedging_rough_vol.p0 import p0_MC

config = {
    'hurst_values': [0.1, 0.2, 0.3, 0.4],
    'trading_periods': [15, 30, 60, 120],
    'model_types': ['stacked'],  # 'standard', 'ia' (=shared cell), or 'stacked'
    'configurations': None,  # None runs the full H x N grid
    'epochs': 75,
    'batch_size': 1024,
    'learning_rate': 5e-3,
    'hidden_size': 32,
    'stacked_hidden_size': 10,
    'pricing_paths': 1_000_000,
    'pricing_batch_size': 1000,
    'seed': 42,
    'device': 'auto',
    'threads': None,
    'data_dir': PROJECT_ROOT / 'data' / 'simulated',
    'result_dir': Path(__file__).resolve().parent / 'result',
}

TRAIN_PATHS = 90_000
VAL_PATHS = 10_000
STRIKE = 100.0
MARKET = dict(S0=100.0, T=30 / 365, V0=0.235**2, nu=1.9, rho=-0.7)

# Note : the LSTMHedger class is not given in the report, it is a simple architecture that does not perform 
# do as well as the IA_LSTMHedger, which we study more in depth
MODEL_CLASSES = {'standard': LSTMHedger, 'ia': IA_LSTMHedger, 'stacked': StackedCells_LSTM}


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


#this function provies the vega factor for training the stacked LSTM cells
def holdings_scale(model):
    if isinstance(model, StackedCells_LSTM):
        factor = MARKET['S0'] * math.sqrt(MARKET['T']) / (2 * math.sqrt(2 * math.pi * MARKET['V0']))
        return [1.0, factor]
    return [1.0, 100.0]


#This function allows the training loop to switch between training losses in function of the model being trained
def model_loss(model, prices, option_price):
    if isinstance(model, StackedCells_LSTM):
        return hedging_loss_vega_scaled(model, prices, STRIKE, option_price,
                                        MARKET['S0'], MARKET['V0'], MARKET['T'])
    return hedging_loss_scaled(model, prices, STRIKE, option_price)


def load_batch(data, indices, device):
    return torch.from_numpy(np.array(data[indices], dtype=np.float32, copy=True)).to(device)


def evaluate(model, data, config, option_price, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(data), config['batch_size']):
            prices = load_batch(data, slice(start, start + config['batch_size']), device)
            total += model_loss(model, prices, option_price).item() * len(prices)
    return total / len(data)


def train_model(model_name, h, n, train, val, test, option_price, config, device, output_dir):
    seed_everything(config['seed'])
    hidden_size = config['stacked_hidden_size'] if model_name == 'stacked' else config['hidden_size']
    model = MODEL_CLASSES[model_name](hidden_size=hidden_size, strike=STRIKE, log_moneyness=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    output_dir.mkdir(parents=True)
    train_losses, val_losses = [], []
    best_loss, best_epoch = float('inf'), 0
    print(f'\n{model_name} | H={h}, N={n} | p0={option_price:.6f} | {device}', flush=True)

    for epoch in range(1, config['epochs']+1):
        model.train()
        indices = np.random.permutation(len(train))
        total = 0.0
        for start in range(0, len(train), config['batch_size']):
            prices = load_batch(train, indices[start:start + config['batch_size']], device)
            optimizer.zero_grad()
            loss = model_loss(model, prices, option_price)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(prices)

        train_losses.append(total / len(train))
        val_losses.append(evaluate(model, val, config, option_price, device))
        improved = val_losses[-1] < best_loss #boolean that says if curr epoch is better than curr best
        if improved:
            best_loss, best_epoch = val_losses[-1], epoch

        # Keep the metadata used to reload models in the analysis notebook
        checkpoint = {
            'model_type': model_name, 'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'hidden_size': hidden_size, 'strike': STRIKE, 'option_price': option_price,
            'H': h, 'alpha': round(h - 0.5, 1), 'N': n,
            'epoch': epoch, 'best_epoch': best_epoch, 'best_val_loss': best_loss,
            'log-moneyness': True, 'log_forward_var': True, 'normalized_ttm': True,
            'holdings_scale': holdings_scale(model), 'market': MARKET,
            'train_losses': train_losses, 'val_losses': val_losses,
        }
        if improved:
            torch.save(checkpoint, output_dir / 'best.pt')
        torch.save(checkpoint, output_dir / 'last.pt')
        print(f"Epoch {epoch}/{config['epochs']} | train {train_losses[-1]:.6f} | "
              f"val {val_losses[-1]:.6f} | best epoch {best_epoch}", flush=True)

    last_test = evaluate(model, test, config, option_price, device)
    best = torch.load(output_dir / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(best['model_state_dict'])
    best_test = evaluate(model, test, config, option_price, device)
    with (output_dir / 'history.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['epoch', 'train_MSE', 'val_MSE'])
        writer.writerows((i, train_loss, val_loss) for i, (train_loss, val_loss)
                         in enumerate(zip(train_losses, val_losses), start=1))
    print(f'Test MSE: best={best_test:.6f}, last={last_test:.6f}', flush=True)
    return dict(H=h, N=n, model=model_name, p0=option_price, best_epoch=best_epoch,
                best_val_MSE=best_loss, best_test_MSE=best_test,
                last_val_MSE=val_losses[-1], last_test_MSE=last_test)


def run_experiments(config):
    if config['threads'] is not None:
        torch.set_num_threads(config['threads'])
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if config['device'] == 'auto' else config['device'])
    configurations = config['configurations']
    if configurations is None:
        configurations = [(h, n) for h in config['hurst_values'] for n in config['trading_periods']]
    sweep_dir = Path(config['result_dir']) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    sweep_dir.mkdir(parents=True)
    results = []

    for h, n in configurations:
        #Use existing local datasets, only the premium is newly simulated
        folder = Path(config['data_dir']) / f'alpha_{h - 0.5:.1f}' / f'N_{n}'
        train = np.load(folder / 'train.npy', mmap_mode='r')
        test = np.load(folder / 'test.npy', mmap_mode='r')
        train_data, val_data = train[:TRAIN_PATHS], train[TRAIN_PATHS:]
        print(f'Loading {folder}: {len(train_data)} train, {len(val_data)} validation, {len(test)} test', flush=True)
        seed_everything(config['seed'])
        option_price = p0_MC(M=config['pricing_paths'], K=STRIKE,
                             batch_size=config['pricing_batch_size'], H=h, N=n, **MARKET)
        for model_name in config['model_types']:
            output_dir = sweep_dir / f'H_{h:.1f}' / f'N_{n}' / model_name
            results.append(train_model(model_name, h, n, train_data, val_data, test,
                                       option_price, config, device, output_dir))

    with (sweep_dir / 'results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f'Results saved to {sweep_dir}', flush=True)
    return sweep_dir


if __name__ == '__main__':
    run_experiments(config)
