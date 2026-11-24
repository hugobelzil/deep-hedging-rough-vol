"""Small integration checks; no production datasets or full sweeps are needed."""

import contextlib
import csv
import gc
import io
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import torch

from LSTMs import runner


class RunnerTests(unittest.TestCase):
    def setUp(self):
        (runner.PROJECT_ROOT / "tmp").mkdir(exist_ok=True)
        # Ordinary inherited permissions avoid Windows' restricted mode-0700 temp ACL.
        self.root = runner.PROJECT_ROOT / "tmp" / f"runner-test-{uuid.uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(self.remove_fixture)
        self.data_dir = self.root / "data"
        rng = np.random.default_rng(123)
        for h, n in [(0.1, 2), (0.1, 3), (0.4, 2)]:
            folder = self.data_dir / f"alpha_{h - 0.5:.1f}" / f"N_{n}"
            folder.mkdir(parents=True)
            for split, count in [("train", 11), ("test", 7)]:
                shocks = np.cumsum(rng.normal(0, 0.01, size=(count, n, 2)), axis=1)
                asset_paths = np.concatenate([np.zeros((count, 1, 2)), shocks], axis=1)
                asset_paths = np.exp(asset_paths) * [runner.MARKET["S0"], runner.MARKET["V0"]]
                ttm = np.broadcast_to(np.linspace(1, 0, n + 1), (count, n + 1))
                np.save(folder / f"{split}.npy", np.concatenate([asset_paths, ttm[..., None]], axis=2))
        self.previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, self.previous_threads)

    def remove_fixture(self):
        root = self.root.resolve()
        expected_parent = (runner.PROJECT_ROOT / "tmp").resolve()
        if root.parent != expected_parent or not root.name.startswith("runner-test-"):
            raise ValueError("Unexpected test cleanup path.")
        # Mock call records can form cycles retaining NumPy memory maps on Windows.
        gc.collect()
        shutil.rmtree(root)

    def config(self, **changes):
        return {
            **runner.config,
            "data_dir": self.data_dir,
            "result_dir": self.root / "results",
            "epochs": 2,
            "batch_size": 5,
            "hidden_size": 4,
            "pricing_paths": 23,
            "pricing_batch_size": 7,
            "threads": 1,
            "device": "cpu",
            **changes,
        }

    def execute(self, config):
        with patch.object(runner, "TRAIN_PATHS", 8), patch.object(runner, "VAL_PATHS", 3):
            with contextlib.redirect_stdout(io.StringIO()):
                return runner.run_experiments(config)

    def test_sweep_and_subset_reproduce_both_architectures(self):
        sweep = self.execute(self.config(model_types=["standard", "ia"],
                                         hurst_values=[0.1, 0.4], trading_periods=[2]))
        with (sweep / "results.csv").open(newline="") as file:
            results = list(csv.DictReader(file))
        self.assertEqual(len(results), 4)
        for h, n in [(0.1, 2), (0.4, 2)]:
            pair = sweep / f"H_{h:.1f}" / f"N_{n}"
            checkpoints = [torch.load(pair / name / "last.pt", weights_only=True) for name in ("standard", "ia")]
            self.assertEqual(checkpoints[0]["option_price"], checkpoints[1]["option_price"])
            for checkpoint in checkpoints:
                self.assertEqual(checkpoint["epoch"], 2)
                self.assertEqual(len(checkpoint["val_losses"]), 2)
                self.assertTrue(np.isfinite(checkpoint["train_losses"]).all())
        # Running the second pair alone must reproduce its weights and shuffle.
        subset = self.execute(self.config(model_types=["ia"], configurations=[(0.4, 2)]))
        original = torch.load(sweep / "H_0.4/N_2/ia/last.pt", weights_only=True)
        repeated = torch.load(subset / "H_0.4/N_2/ia/last.pt", weights_only=True)
        self.assertEqual(original["train_losses"], repeated["train_losses"])
        for name, value in original["model_state_dict"].items():
            torch.testing.assert_close(value, repeated["model_state_dict"][name], rtol=0, atol=0)

    def test_best_checkpoint_survives_a_worse_last_epoch(self):
        # Force a validation regression while retaining real backward/optimizer steps.
        with patch.object(runner, "evaluate", side_effect=[0.5, 2.0, 1.5, 1.2]):
            sweep = self.execute(self.config(model_types=["standard"], configurations=[(0.1, 3)]))
        folder = sweep / "H_0.1/N_3/standard"
        best = torch.load(folder / "best.pt", weights_only=True)
        last = torch.load(folder / "last.pt", weights_only=True)
        self.assertEqual(best["epoch"], 1)
        self.assertEqual(last["epoch"], 2)
        self.assertEqual(last["best_epoch"], 1)
        self.assertTrue(any(not torch.equal(value, last["model_state_dict"][name])
                            for name, value in best["model_state_dict"].items()))
        # A fresh model reloads the independently saved earlier weights.
        model = runner.LSTMHedger(hidden_size=best["hidden_size"], strike=best["strike"])
        model.load_state_dict(best["model_state_dict"])
        prices = torch.from_numpy(np.load(self.data_dir / "alpha_-0.4/N_3/test.npy").astype(np.float32))
        loss = runner.hedging_loss_scaled(model, prices, best["strike"], best["option_price"])
        self.assertTrue(torch.isfinite(loss))

    def test_stacked_uses_vega_scale_for_training_and_evaluation(self):
        sweep = self.execute(self.config(model_types=["stacked"], configurations=[(0.1, 3)]))
        folder = sweep / "H_0.1/N_3/stacked"
        checkpoint = torch.load(folder / "best.pt", weights_only=True)
        self.assertEqual(checkpoint["hidden_size"], 10)
        factor = runner.MARKET["S0"] * np.sqrt(runner.MARKET["T"]) / (2 * np.sqrt(2 * np.pi * runner.MARKET["V0"]))
        self.assertAlmostEqual(checkpoint["holdings_scale"][1], factor)
        model = runner.StackedCells_LSTM(hidden_size=checkpoint["hidden_size"], strike=checkpoint["strike"])
        model.load_state_dict(checkpoint["model_state_dict"])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1717)
        prices = torch.from_numpy(np.load(self.data_dir / "alpha_-0.4/N_3/test.npy").astype(np.float32))
        with torch.no_grad():
            holdings = model(prices) * prices.new_tensor([1.0, factor])
            gain = (holdings * (prices[:, 1:, :2] - prices[:, :-1, :2])).sum((1, 2))
            payoff = (prices[:, -1, 0] - checkpoint["strike"]).clamp_min(0)
            expected = (checkpoint["option_price"] + gain - payoff).square().mean().item()
        with (sweep / "results.csv").open(newline="") as file:
            result = next(csv.DictReader(file))
        self.assertAlmostEqual(float(result["best_test_MSE"]), expected, places=5)
        self.assertTrue((sweep / "source/stacked_cells.py").is_file())


if __name__ == "__main__":
    unittest.main()
