"""plotting bullshit to look good, thank you claude for making this shit easier
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
FULL_WIDTH = 7.2
H_COLORS = ["C0", "C1", "C2", "C3"]
REFERENCE_LINES = dict(
    zero=dict(color="k", linewidth=0.6, linestyle="-", label=r"Zero P\&L"),
    q05=dict(color="k", linewidth=0.8, linestyle="--", label="5th percentile"),
    q01=dict(color="k", linewidth=0.8, linestyle=":", label="1st percentile"),
)
LOSS_STYLE = dict(
    train_losses=dict(label="Train", color="C0", linestyle="-"),
    val_losses=dict(label="Validation", color="C3", linestyle="--"),
    test_losses=dict(label="Test", color="C2", linestyle=":"),
)


def setup() -> Path:
    """Apply the SciencePlots style; returns the results directory."""
    import scienceplots  # noqa: F401  (registers the styles)

    plt.style.use(["science", "nature"])
    plt.rcParams["figure.dpi"] = 150
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def print_summary_table(rows: dict, key_header: str, reference: dict = None,
                        reference_header: str = "paper") -> None:
    """Summary-table columns for rows {label: pnl_summary with p0}.

    reference: optional {label: value} printed next to the MSE (e.g. the paper's losses).
    """
    width = max(len(key_header), *map(len, rows))
    ref = f" {reference_header:>7}" if reference else ""
    header = (f"{key_header:>{width}} {'p0':>7} {'MSE':>7} {'± SE':>7}{ref} {'mean':>8} {'± SE':>7} "
              f"{'std':>7} {'q01':>7} {'q05':>7} {'worst 5%':>9}")
    print(header)
    print("-" * len(header))
    for label, s in rows.items():
        ref = ""
        if reference:
            value = reference.get(label)
            ref = f" {value:>7.2f}" if value is not None else f" {'':>7}"
        print(f"{label:>{width}} {s['p0']:>7.4f} {s['mse']:>7.4f} {s['mse_se']:>7.4f}{ref} "
              f"{s['mean']:>8.4f} {s['mean_se']:>7.4f} {s['std']:>7.4f} {s['q01']:>7.3f} "
              f"{s['q05']:>7.3f} {s['worst_5']:>9.3f}")


def figure_legend(fig, ax, ncols=None) -> None:
    from matplotlib.container import Container
    entries = sorted(zip(*ax.get_legend_handles_labels()),
                     key=lambda entry: not isinstance(entry[0], Container))
    handles, labels = zip(*entries)
    fig.legend(handles, labels, loc="outside lower center", ncols=ncols or len(labels))


def label_bottom_row(axes, label: str) -> None:
    for ax in np.atleast_2d(axes)[-1]:
        ax.set_xlabel(label)


def pnl_reference_lines(ax, pnl: np.ndarray, suffix: str = "") -> None:
    ax.axvline(0, **REFERENCE_LINES["zero"])
    for key, q in (("q05", 0.05), ("q01", 0.01)):
        style = REFERENCE_LINES[key] | dict(label=REFERENCE_LINES[key]["label"] + suffix)
        ax.axvline(np.quantile(pnl, q), **style)


def plot_loss_curves(ax, checkpoint: dict) -> None:
    for key, style in LOSS_STYLE.items():
        if key not in checkpoint:       # test losses are only recorded on real data
            continue
        losses = checkpoint[key]
        ax.plot(np.arange(1, len(losses) + 1), losses, **style)
    ax.set_yscale("log")


def loss_curves_by_H(checkpoints: dict, title: str, filename: str = None, key: str = "H"):
    """One panel per H (or per N with key="N"): train/validation loss per epoch."""
    fig, axes = plt.subplots(1, len(checkpoints), figsize=(FULL_WIDTH, 2.0), sharey=True,
                             layout="constrained")
    for ax, (H, checkpoint) in zip(np.atleast_1d(axes), checkpoints.items()):
        plot_loss_curves(ax, checkpoint)
        ax.set_title(f"${key} = {H:g}$")
    figure_legend(fig, np.atleast_1d(axes)[0])
    label_bottom_row(axes, "Epoch")
    fig.supylabel("Quadratic hedging loss")
    fig.suptitle(title)
    if filename:
        fig.savefig(RESULTS_DIR / filename, dpi=300)
    return fig, axes


def one_over_n_line(ax, n_values, anchor: float) -> None:
    """Dotted c/N reference, with c chosen so the line passes through `anchor` at the smallest N."""
    n_grid = np.geomspace(min(n_values), max(n_values), 100)
    ax.plot(n_grid, anchor * min(n_values) / n_grid, color="k", linestyle=":", linewidth=1,
            label=r"$\propto 1/N$")
