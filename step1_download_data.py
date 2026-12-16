"""
STEP 1 — Download daily price data for every CANDIDATE stock.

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


def split_factor(yahoo_symbol: str, dates: pd.DatetimeIndex) -> pd.Series:
    """
    How many times the share count has been multiplied by splits/bonuses
    AFTER each date. Yahoo's prices are split-adjusted (a 1:10 split divides
    all older prices by 10), so
        price actually seen on the screen that day = adjusted close x factor.
    We need that "screen price" for the price floor: a ₹15 stock has a
    one-tick spread (₹0.05) of 33 bps, a ₹1,500 stock 0.3 bps.
    """
    splits = yf.Ticker(yahoo_symbol).splits
    factor = pd.Series(1.0, index=dates)
    for when, ratio in splits.items():
        when = pd.Timestamp(when).tz_localize(None).normalize()
        factor[dates < when] *= ratio
    return factor


def download_universe() -> pd.DataFrame:
    """Loop over all stocks, download each, and stack them into one long table."""
    frames = []
    failed = []
    for i, symbol in enumerate(config.CANDIDATES, start=1):
        yahoo_symbol = f"{symbol}.NS"
        df = pd.DataFrame()
        for attempt in range(2):  # retry once: Yahoo sometimes drops a request
            try:
                df = download_one(yahoo_symbol)
            except Exception as err:  # network hiccups, renamed tickers, etc.
                print(f"  ! {symbol}: {err}")
            if not df.empty:
                break
            time.sleep(2)
        if df.empty:
            failed.append(symbol)
            continue
        df["ticker"] = symbol
        try:
            df["screen_close"] = df["close"] * split_factor(yahoo_symbol, df.index)
        except Exception as err:
            print(f"  ! {symbol}: could not get split history ({err})")
            df["screen_close"] = df["close"]
        frames.append(df.reset_index())
        print(f"[{i:3d}/{len(config.CANDIDATES)}] {symbol:12s} {len(df):5d} rows "
              f"from {df.index.min().date()}")
        time.sleep(0.3)  # be polite to Yahoo's servers

    if failed:
        print(f"\nCould not download {len(failed)} symbols: {failed}")
    # Keep a record of what is missing (part of the survivorship story)
    pd.Series(failed, name="ticker", dtype=str).to_csv(
        config.DATA_DIR / "download_failures.csv", index=False)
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

    # 4. Drop today's row: if you run this while the market is open, Yahoo
    #    returns a half-finished day (price and volume still changing).
    prices = prices[prices["date"] < pd.Timestamp.today().normalize()]

    # 5. Drop "ghost" dates where Yahoo has a row for only a handful of stocks
    #    (e.g. 2025-03-18 has exactly one stock). A date where most of the
    #    market is missing would give nonsense cross-sectional ranks.
    count = prices.groupby("date")["ticker"].transform("count")
    typical = prices.groupby("date")["ticker"].count().rolling(21, center=True, min_periods=1).median()
    prices = prices[count >= 0.5 * prices["date"].map(typical)]

    # 5b. One row per (date, ticker), sorted. Sorting matters: all our rolling
    #    windows assume rows are in time order within each ticker.
    prices = prices.drop_duplicates(["date", "ticker"]).sort_values(["ticker", "date"])

    # 6. Remove fake jumps from demergers / bad data (see config.PRICE_FIXES).
    prices = apply_price_fixes(prices)

    # 7. Turnover (traded value in rupees) = shares traded x price.
    #    Used for liquidity filters: we only want stocks we can actually trade
    #    in size without moving the price.
    prices["turnover"] = prices["close"] * prices["volume"]

    # 8. Attach the sector label from config.
    prices["sector"] = prices["ticker"].map(config.CANDIDATES)

    print(f"Cleaning removed {n_before - len(prices)} of {n_before} rows")
    return prices.reset_index(drop=True)


def apply_price_fixes(prices: pd.DataFrame) -> pd.DataFrame:
    """
    For each (ticker, date) in config.PRICE_FIXES, multiply every price
    BEFORE that date by  close(date) / close(previous day).
    After this the return on that date is 0 instead of a fake -60%, and all
    other daily returns are unchanged (scaling a series doesn't change its
    returns). This is exactly how a split adjustment works.
    Volume is left alone; turnover is computed afterwards from the fixed close
    (slightly understating old turnover, which is fine for ranking).
    """
    prices = prices.copy()
    price_cols = ["open", "high", "low", "close"]
    for (ticker, day), reason in config.PRICE_FIXES.items():
        day = pd.Timestamp(day)
        rows = prices[prices["ticker"] == ticker].sort_values("date")
        before = rows[rows["date"] < day]
        on_day = rows[rows["date"] == day]
        if before.empty or on_day.empty:
            print(f"  price fix skipped, {ticker} {day.date()} not in data")
            continue
        ratio = on_day["close"].iloc[0] / before["close"].iloc[-1]
        prices.loc[before.index, price_cols] *= ratio
        print(f"  price fix {ticker} {day.date()}: history x {ratio:.3f} ({reason})")
    return prices


def download_market() -> pd.DataFrame:
    """NIFTY 50 (the market) and India VIX (market fear / volatility)."""
    nifty = download_one(config.MARKET_TICKER)["close"].rename("nifty_close")
    vix = download_one(config.VIX_TICKER)["close"].rename("india_vix")
    market = pd.concat([nifty, vix], axis=1).dropna(subset=["nifty_close"])
    market = market[market.index < pd.Timestamp.today().normalize()]  # drop half-finished today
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
