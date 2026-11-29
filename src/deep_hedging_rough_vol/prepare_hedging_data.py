
"""Prepare historical SPX option hedging episodes.

Creates:
    real_train.npz
    real_val.npz
    real_test.npz
    real_market_prices.npy

Experimental specification:
    Hedging horizon: 30 trading intervals
    Initial maturity: 85–95 calendar days
    Moneyness: 0.83–1.17

Chronological split:
    Training:   2010–2021 (includes COVID)
    Validation: 2022
    Testing:    2023–August 2025
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Experimental parameters
# --------------------------------------------------

N = 30

MIN_START_DAYS_TO_EXPIRY = 75
MIN_INITIAL_MATURITY = 85
MAX_INITIAL_MATURITY = 95

MONEYNESS_LOW = 0.83
MONEYNESS_HIGH = 1.17


# --------------------------------------------------
# Load original datasets
# --------------------------------------------------

def load_data(options_path: Path, spx_path: Path, vx_path: Path):
    """Read the original OptionMetrics, SPX index and VX futures files."""

    options_df = pd.read_csv(options_path, compression="infer")
    spx_df = pd.read_csv(spx_path, compression="infer")
    vix_df = pd.read_csv(vx_path, compression="infer")

    return options_df, spx_df, vix_df


# --------------------------------------------------
# Standardise dates
# --------------------------------------------------

def standardise_dates(options_df, spx_df, vix_df):
    """Convert all trading dates to matching pandas datetime values."""

    options_df["date"] = pd.to_datetime(options_df["date"])
    options_df["exdate"] = pd.to_datetime(options_df["exdate"])

    spx_df["date"] = pd.to_datetime(spx_df["date"])

    # VX dates are integer YYYYMMDD in the original CSV.
    vix_df["date"] = pd.to_datetime(
        vix_df["date"].astype(str),
        format="%Y%m%d"
    )

    return options_df, spx_df, vix_df


# --------------------------------------------------
# Construct aligned market data
# --------------------------------------------------

def make_market_data(spx_df, vix_df):
    """Join SPX and adjusted VX quotes on the aligned trading calendar."""

    spx = spx_df[["date", "close"]].rename(
        columns={"close": "spx_close"}
    )

    vx = vix_df[
        ["date", "contract", "close", "close_raw"]
    ].rename(
        columns={
            "close": "vx_adjusted",
            "close_raw": "vx_raw",
        }
    )

    market_df = (
        pd.merge(
            spx,
            vx,
            on="date",
            how="inner",
            validate="one_to_one"
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    assert market_df["date"].is_unique, (
        "Market dates must be unique."
    )

    assert not market_df.isna().any().any(), (
        "Missing values in market data."
    )

    print("Aligned market dates:", len(market_df))

    return market_df


# --------------------------------------------------
# Add option characteristics
# --------------------------------------------------

def add_option_characteristics(options_df, market_df):
    """Attach SPX prices and calculate strike, moneyness and maturity."""

    options_df = options_df.merge(
        market_df[["date", "spx_close"]],
        on="date",
        how="left",
        validate="many_to_one",
    )

    options_df["strike"] = options_df["strike_price"] / 1000

    options_df["moneyness"] = (
        options_df["spx_close"] / options_df["strike"]
    )

    options_df["days_to_expiry"] = (
        options_df["exdate"] - options_df["date"]
    ).dt.days

    return options_df


# --------------------------------------------------
# Construct hedging episodes
# --------------------------------------------------

def make_episodes(options_df, market_df):
    """Match eligible option quotes across 30 trading intervals."""

    # 1. Identify eligible starting option observations.

    candidate_starts = (
        options_df["moneyness"].between(
            MONEYNESS_LOW,
            MONEYNESS_HIGH
        )
        & (
            options_df["days_to_expiry"]
            >= MIN_START_DAYS_TO_EXPIRY
        )
        & (options_df["best_bid"] > 0)
        & (
            options_df["best_offer"]
            >= options_df["best_bid"]
        )
    )

    print(
        "Eligible starting observations:",
        candidate_starts.sum()
    )

    starts = options_df.loc[
        candidate_starts,
        [
            "date",
            "optionid",
            "exdate",
            "strike",
            "moneyness",
            "best_bid",
            "best_offer",
        ],
    ].copy()

    starts = starts.rename(
        columns={
            "date": "start_date",
            "best_bid": "start_bid",
            "best_offer": "start_ask",
        }
    )

    # 2. Create every possible 30-interval market window.

    episode_dates = pd.DataFrame(
        {
            "start_date": market_df["date"].iloc[:-N].to_numpy(),
            "end_date": market_df["date"].iloc[N:].to_numpy(),
        }
    )

    # 3. Assign the correct end date to each eligible start.

    episodes = starts.merge(
        episode_dates,
        on="start_date",
        how="inner",
        validate="many_to_one",
    )

    # 4. Find the ending quotation for the SAME option contract.

    end_quotes = options_df[
        [
            "date",
            "optionid",
            "best_bid",
            "best_offer",
        ]
    ].rename(
        columns={
            "date": "end_date",
            "best_bid": "end_bid",
            "best_offer": "end_ask",
        }
    )

    episodes = episodes.merge(
        end_quotes,
        on=["end_date", "optionid"],
        how="inner",
        validate="many_to_one",
    )

    # 5. Require a valid ending quote and an unexpired contract.

    valid_ends = (
        (episodes["end_bid"] > 0)
        & (
            episodes["end_ask"]
            >= episodes["end_bid"]
        )
        & (episodes["exdate"] > episodes["end_date"])
    )

    episodes = episodes.loc[valid_ends].copy()

    # 6. Calculate midpoint option values.

    episodes["C0"] = (
        episodes["start_bid"] + episodes["start_ask"]
    ) / 2

    episodes["CT"] = (
        episodes["end_bid"] + episodes["end_ask"]
    ) / 2

    print("\nUsable episodes before maturity filter:", len(episodes))
    print("Distinct starting dates:", episodes["start_date"].nunique())
    print("Distinct option contracts:", episodes["optionid"].nunique())

    return episodes


# --------------------------------------------------
# Apply initial maturity restriction
# --------------------------------------------------

def filter_initial_maturity(episodes):
    """Keep options with initial maturity between 85 and 95 days."""

    episodes["initial_days_to_expiry"] = (
        episodes["exdate"] - episodes["start_date"]
    ).dt.days

    episodes = episodes.loc[
        episodes["initial_days_to_expiry"].between(
            MIN_INITIAL_MATURITY,
            MAX_INITIAL_MATURITY
        )
    ].copy()

    print("\nEpisodes after 85–95 day maturity filter:", len(episodes))

    print("\nInitial maturity distribution:")
    print(episodes["initial_days_to_expiry"].describe())

    return episodes


# --------------------------------------------------
# Attach market indices
# --------------------------------------------------

def attach_market_indices(episodes, market_df):
    """Store where each episode begins in the shared market-price array."""

    date_to_idx = pd.Series(
        market_df.index.to_numpy(),
        index=market_df["date"],
    )

    episodes["start_idx"] = (
        episodes["start_date"]
        .map(date_to_idx)
        .astype("int32")
    )

    # Verify that every episode spans exactly 30 market intervals.

    end_idx = (
        episodes["end_date"]
        .map(date_to_idx)
        .to_numpy()
    )

    assert np.all(
        end_idx == episodes["start_idx"].to_numpy() + N
    ), "Some episodes do not span exactly 30 market trading intervals."

    market_prices = market_df[
        ["spx_close", "vx_adjusted"]
    ].to_numpy(dtype=np.float64)

    assert np.isfinite(market_prices).all(), (
        "Non-finite market prices."
    )

    assert (market_prices > 0).all(), (
        "Non-positive market prices."
    )

    return episodes, market_prices


# --------------------------------------------------
# Chronological train / validation / test split
# --------------------------------------------------

def chronological_split(episodes):
    """
    Training:   2010–2021 (includes COVID)
    Validation: 2022
    Testing:    2023–August 2025

    Episodes crossing the training or validation
    boundaries are excluded.
    """

    train = episodes.loc[
        (episodes["start_date"] < "2022-01-01")
        & (episodes["end_date"] < "2022-01-01")
    ].copy()

    val = episodes.loc[
        (episodes["start_date"] >= "2022-01-01")
        & (episodes["end_date"] < "2023-01-01")
    ].copy()

    test = episodes.loc[
        (episodes["start_date"] >= "2023-01-01")
        & (episodes["end_date"] <= "2025-08-31")
    ].copy()

    print("\nChronological split:")

    print("Training episodes:", len(train))
    print("Validation episodes:", len(val))
    print("Testing episodes:", len(test))

    for name, data in [
        ("Training", train),
        ("Validation", val),
        ("Testing", test),
    ]:
        if len(data) > 0:
            print(
                f"{name} date range: "
                f"{data['start_date'].min().date()} "
                f"to {data['end_date'].max().date()}"
            )
        else:
            print(f"{name}: EMPTY")

    assert len(train) > 0, "Training dataset is empty."
    assert len(val) > 0, "Validation dataset is empty."
    assert len(test) > 0, "Testing dataset is empty."

    return train, val, test


# --------------------------------------------------
# Save episode datasets
# --------------------------------------------------

def save_episodes(filename: Path, data):
    """Save episode values without duplicating overlapping market paths."""

    np.savez_compressed(
        filename,
        start_idx=data["start_idx"].to_numpy(dtype=np.int32),
        C0=data["C0"].to_numpy(dtype=np.float32),
        CT=data["CT"].to_numpy(dtype=np.float32),
        strike=data["strike"].to_numpy(dtype=np.float32),
        start_date=data["start_date"].to_numpy(
            dtype="datetime64[D]"
        ),
        end_date=data["end_date"].to_numpy(
            dtype="datetime64[D]"
        ),
    )


# --------------------------------------------------
# Main data preparation pipeline
# --------------------------------------------------

def prepare_hedging_data(
    options_path,
    spx_path,
    vx_path,
    output_dir
):
    """Run the complete historical data preparation pipeline."""

    # Load original datasets.

    options_df, spx_df, vix_df = load_data(
        options_path,
        spx_path,
        vx_path
    )

    # Standardise dates.

    options_df, spx_df, vix_df = standardise_dates(
        options_df,
        spx_df,
        vix_df
    )

    # Construct aligned market data.

    market_df = make_market_data(
        spx_df,
        vix_df
    )

    # Verify option dates exist in the aligned market calendar.

    assert options_df["date"].isin(
        market_df["date"]
    ).all(), (
        "Some option dates are missing from the aligned market calendar."
    )

    # Add option characteristics.

    options_df = add_option_characteristics(
        options_df,
        market_df
    )

    # Construct 30-interval episodes.

    episodes = make_episodes(
        options_df,
        market_df
    )

    # Apply 85–95 calendar-day initial maturity restriction.

    episodes = filter_initial_maturity(episodes)

    # Attach market indices and create shared market-price array.

    episodes, market_prices = attach_market_indices(
        episodes,
        market_df
    )

    # Create updated chronological splits.

    train, val, test = chronological_split(episodes)

    # Save datasets.

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_episodes(
        output_dir / "real_train.npz",
        train
    )

    save_episodes(
        output_dir / "real_val.npz",
        val
    )

    save_episodes(
        output_dir / "real_test.npz",
        test
    )

    np.save(
        output_dir / "real_market_prices.npy",
        market_prices
    )

    print("\nAll empirical datasets saved successfully.")
    print("Output folder:", output_dir.resolve())


# --------------------------------------------------
# Command-line interface
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Prepare historical 30-step SPX/VX hedging episodes."
        )
    )

    parser.add_argument(
        "--options",
        type=Path,
        required=True,
        help="Original options CSV or .csv.gz path",
    )

    parser.add_argument(
        "--spx",
        type=Path,
        required=True,
        help="SPX index prices CSV path",
    )

    parser.add_argument(
        "--vx",
        type=Path,
        required=True,
        help="Adjusted VIX futures CSV path",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for generated arrays",
    )

    args = parser.parse_args()

    prepare_hedging_data(
        args.options,
        args.spx,
        args.vx,
        args.output_dir
    )


if __name__ == "__main__":
    main()
