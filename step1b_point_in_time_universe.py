"""
STEP 1b — Build a POINT-IN-TIME universe: which stocks we were allowed to
trade on each date, using only information available on that date.

What this script produces
-------------------------
data/universe.parquet : one row per (date, ticker) for every stock that was
                        in the tradable universe on that date
outputs/step1b_universe_size.png : universe size and churn over time

Why this matters (survivorship bias)
------------------------------------
If you backtest on "today's top 100 stocks", every stock you trade survived
and grew until today. That is information nobody had in 2016. Stocks that
collapsed (RCOM, UNITECH, YESBANK ...) are missing, and stocks that became
big later (TRENT, BEL, HAL ...) are traded during years when they were small.
Both effects make backtests look better than reality.

The rule we use instead (a common, simple, defensible choice):
    On the first trading day of each month, rank all candidates by their
    median daily traded value (turnover, in rupees) over the PREVIOUS
    ~3 months. The top UNIVERSE_SIZE stocks form the universe for that month.

This rule only looks backward, so it is point-in-time. It is close in spirit
to how NSE picks NIFTY 100 members (by size and liquidity), but it does not
need historical index files, which are hard to get for free.

Run:  python step1b_point_in_time_universe.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config


def build_universe(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.sort_values(["ticker", "date"]).copy()
    g = prices.groupby("ticker")

    # Liquidity known at the START of day t = median turnover of the previous
    # UNIVERSE_LOOKBACK days. shift(1) makes sure day t itself is not used.
    prices["liq"] = g["turnover"].transform(
        lambda s: s.rolling(config.UNIVERSE_LOOKBACK).median().shift(1))
    # How many days of history the stock had BEFORE day t
    prices["history_days"] = g.cumcount()

    # Rebalance dates = first trading day of each month (from the NIFTY calendar
    # of all trading dates we have).
    all_dates = pd.Series(sorted(prices["date"].unique()))
    month = all_dates.dt.to_period("M")
    rebalance_dates = all_dates[month != month.shift(1)]

    members = []
    for i, d in enumerate(rebalance_dates):
        snap = prices[prices["date"] == d]
        snap = snap[(snap["history_days"] >= config.MIN_HISTORY_DAYS) & snap["liq"].notna()]
        top = snap.nlargest(config.UNIVERSE_SIZE, "liq")["ticker"]
        # The selection holds until the next rebalance date
        next_d = rebalance_dates.iloc[i + 1] if i + 1 < len(rebalance_dates) else None
        period = all_dates[(all_dates >= d) & ((all_dates < next_d) if next_d is not None else True)]
        members.append(pd.MultiIndex.from_product([period, top], names=["date", "ticker"])
                       .to_frame(index=False))

    universe = pd.concat(members, ignore_index=True)
    # A member must actually trade on that day (e.g. not suspended)
    universe = universe.merge(prices[["date", "ticker"]], on=["date", "ticker"])
    return universe


def report(universe: pd.DataFrame) -> None:
    size = universe.groupby("date").size()
    print(f"Universe from {size.index.min().date()} to {size.index.max().date()}, "
          f"avg {size.mean():.0f} stocks per day")

    # Membership by year: who was in, who came in, who left
    by_year = universe.assign(year=universe["date"].dt.year).groupby("year")["ticker"].apply(set)
    print("\nYear | members | joined since last year | left since last year")
    prev = None
    for year, names in by_year.items():
        joined = sorted(names - prev) if prev is not None else []
        left = sorted(prev - names) if prev is not None else []
        print(f"{year} | {len(names):3d} | {', '.join(joined[:8]) + (' ...' if len(joined) > 8 else '')}"
              f" | {', '.join(left[:8]) + (' ...' if len(left) > 8 else '')}")
        prev = names

    # The survivorship check: how different is the 2016 universe from today's?
    first_year = by_year.index[by_year.index >= 2016][0]
    today = by_year.iloc[-1]
    then = by_year.loc[first_year]
    print(f"\nOf the {len(today)} names in the {by_year.index[-1]} universe, only "
          f"{len(today & then)} were also in it during {first_year}.")
    print(f"Names in the {first_year} universe that are NOT in today's: "
          f"{', '.join(sorted(then - today))}")

    # Chart: universe size (should be flat at UNIVERSE_SIZE once enough stocks exist)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(size.index, size.values)
    ax.set_ylabel("Stocks in universe")
    ax.set_title("Point-in-time universe size (top by trailing turnover, monthly)")
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "step1b_universe_size.png", dpi=120)


if __name__ == "__main__":
    prices = pd.read_parquet(config.PRICES_FILE)
    universe = build_universe(prices)
    universe.to_parquet(config.UNIVERSE_FILE, index=False)
    print(f"Saved {len(universe):,} (date, ticker) rows -> {config.UNIVERSE_FILE}\n")
    report(universe)
