"""
STEP 1 — Download daily price data for our NSE stocks.

What this script produces
-------------------------
data/prices.parquet : one row per (date, ticker) with open, high, low, close, volume
data/market.parquet : one row per date with the NIFTY 50 close and India VIX

Finance concepts used here
--------------------------
* OHLCV: every trading day a stock has an Open price (first trade), High,
  Low, Close (last trade, ~3:30 pm IST) and Volume (number of shares traded).
* Corporate actions: when a company does a 1:2 stock split, the price halves
  overnight even though nobody lost money. Dividends also make the price drop
  on the ex-date. "Adjusted" prices rewrite history so these events do not
  show up as fake returns. We ask Yahoo for adjusted prices (auto_adjust=True).
* "Long" data format: instead of a wide table with one column per stock, we
  stack everything into rows of (date, ticker, ...). This makes grouping
  "per stock" (time-series features) and "per date" (cross-sectional ranks)
  very easy with pandas groupby.

Run:  python step1_download_data.py
"""

import time

import pandas as pd
import yfinance as yf

import config


def download_one(yahoo_symbol: str) -> pd.DataFrame:
    """Download the full daily history for ONE symbol and return a clean table."""
    df = yf.download(
        yahoo_symbol,
        start=config.START_DATE,
        end=config.END_DATE,
        auto_adjust=True,        # adjust OHLC for splits and dividends
        progress=False,
        multi_level_index=False, # plain column names: Open, High, Low, Close, Volume
    )
    if df.empty:
        return df
    df = df.rename(columns=str.lower)          # Open -> open, etc.
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df[["open", "high", "low", "close", "volume"]]


def download_universe() -> pd.DataFrame:
    """Loop over all stocks, download each, and stack them into one long table."""
    frames = []
    failed = []
    for i, symbol in enumerate(config.UNIVERSE, start=1):
        yahoo_symbol = f"{symbol}.NS"
        try:
            df = download_one(yahoo_symbol)
        except Exception as err:  # network hiccups, renamed tickers, etc.
            print(f"  ! {symbol}: {err}")
            df = pd.DataFrame()
        if df.empty:
            failed.append(symbol)
            continue
        df["ticker"] = symbol
        frames.append(df.reset_index())
        print(f"[{i:3d}/{len(config.UNIVERSE)}] {symbol:12s} {len(df):5d} rows "
              f"from {df.index.min().date()}")
        time.sleep(0.3)  # be polite to Yahoo's servers

    if failed:
        print(f"\nCould not download {len(failed)} symbols: {failed}")
    return pd.concat(frames, ignore_index=True)


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Remove rows that would create fake signals later."""
    n_before = len(prices)

    # 1. Remove rows with missing or non-positive prices (bad ticks).
    price_cols = ["open", "high", "low", "close"]
    prices = prices.dropna(subset=price_cols)
    prices = prices[(prices[price_cols] > 0).all(axis=1)]

    # 2. Remove days with zero volume (stock suspended / holiday glitch):
    #    a "price" on a day nobody traded is not a price you could trade at.
    prices = prices[prices["volume"] > 0]

    # 3. Sanity check: high must be the highest and low the lowest price of the day.
    ok = (prices["high"] >= prices[["open", "close"]].max(axis=1) - 1e-6) & \
         (prices["low"] <= prices[["open", "close"]].min(axis=1) + 1e-6)
    prices = prices[ok]

    # 4. One row per (date, ticker), sorted. Sorting matters: all our rolling
    #    windows assume rows are in time order within each ticker.
    prices = prices.drop_duplicates(["date", "ticker"]).sort_values(["ticker", "date"])

    # 5. Turnover (traded value in rupees) = shares traded x price.
    #    Used for liquidity filters: we only want stocks we can actually trade
    #    in size without moving the price.
    prices["turnover"] = prices["close"] * prices["volume"]

    # 6. Attach the sector label from config.
    prices["sector"] = prices["ticker"].map(config.UNIVERSE)

    print(f"Cleaning removed {n_before - len(prices)} of {n_before} rows")
    return prices.reset_index(drop=True)


def download_market() -> pd.DataFrame:
    """NIFTY 50 (the market) and India VIX (market fear / volatility)."""
    nifty = download_one(config.MARKET_TICKER)["close"].rename("nifty_close")
    vix = download_one(config.VIX_TICKER)["close"].rename("india_vix")
    market = pd.concat([nifty, vix], axis=1).dropna(subset=["nifty_close"])
    market["india_vix"] = market["india_vix"].ffill()  # VIX has a few missing days
    return market.reset_index()


if __name__ == "__main__":
    print("Downloading stocks ...")
    prices = clean_prices(download_universe())
    prices.to_parquet(config.PRICES_FILE, index=False)
    print(f"Saved {len(prices):,} rows for {prices['ticker'].nunique()} stocks "
          f"-> {config.PRICES_FILE}")

    print("\nDownloading NIFTY 50 and India VIX ...")
    market = download_market()
    market.to_parquet(config.MARKET_FILE, index=False)
    print(f"Saved {len(market):,} days -> {config.MARKET_FILE}")

    # Quick look so you can eyeball the data
    print("\nSample:")
    print(prices[prices["ticker"] == "RELIANCE"].tail())
