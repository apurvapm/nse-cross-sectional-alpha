"""
STEP 2 — Turn raw prices into features (inputs) and a label (the target).

What this script produces
-------------------------
data/features.parquet : one row per (date, ticker) with
    f_*          cross-sectionally ranked features in [-0.5, 0.5]  (model inputs)
    fwd_ret      the stock's actual return over the next 5 days
    resid_ret    fwd_ret minus the part explained by the market (beta x NIFTY move)
    y_rank       resid_ret ranked across stocks on that date (training target)
    plus regime columns (india_vix, mkt_vol_20d) that we use in later steps.

The ONE rule that matters most: no look-ahead
--------------------------------------------
A feature for date t may only use information known at the close of day t.
A label for date t is about the future (t+1 ... t+5). Every rolling window
below therefore looks BACKWARD (rolling, shift(+k)), and only the label uses
shift(-k). If a feature accidentally peeks into the future, the backtest
will look amazing and be worthless. Re-check this whenever you add a feature.

Run:  python step2_build_features.py
"""

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------------------
# 2a. Per-stock (time-series) features
# ---------------------------------------------------------------------------
def time_series_features(g: pd.DataFrame) -> pd.DataFrame:
    """
    Compute features for ONE stock. `g` holds that stock's rows sorted by date.
    Each feature is a column; row t only uses rows <= t.
    """
    out = pd.DataFrame(index=g.index)
    close, open_, high, low = g["close"], g["open"], g["high"], g["low"]
    volume, turnover = g["volume"], g["turnover"]

    r1 = close.pct_change()                 # daily return: close_t / close_{t-1} - 1
    out["ret_1d"] = r1

    # --- Momentum and reversal -------------------------------------------
    # Past returns over different horizons. Research on Indian stocks finds
    # medium-term winners (3-12 months) tend to keep winning ("momentum") while
    # very short-term moves (1-5 days) tend to partly reverse ("reversal").
    # We feed the raw returns; the model decides the sign of each effect.
    for n in (5, 21, 63, 126):
        out[f"ret_{n}d"] = close / close.shift(n) - 1
    # Classic "12-1 momentum": return from 12 months ago to 1 month ago.
    # Skipping the last month avoids mixing momentum with short-term reversal.
    out["mom_12_1"] = close.shift(21) / close.shift(252) - 1
    # How far below its 52-week high is the stock? (0 = at the high)
    out["dist_52w_high"] = close / close.rolling(252).max() - 1

    # --- Volatility ---------------------------------------------------------
    # Realized volatility = how much the price wiggles day to day.
    out["vol_20d"] = r1.rolling(20).std()
    # Parkinson volatility uses the day's high-low range, which captures
    # intraday swings that close-to-close returns miss.
    hl = np.log(high / low) ** 2
    out["park_vol_20d"] = np.sqrt(hl.rolling(20).mean() / (4 * np.log(2)))

    # --- Liquidity ----------------------------------------------------------
    # Amihud illiquidity: how much the price moves per rupee traded.
    # Big value = a small order moves the price a lot = illiquid stock.
    out["amihud_20d"] = (r1.abs() / turnover).rolling(20).mean()
    # Volume surge: today's volume vs its 20-day average (news / attention).
    out["volume_surge"] = volume / volume.rolling(20).mean()
    # Size of trading activity (log because it spans several orders of magnitude)
    out["turnover_med_20d"] = turnover.rolling(20).median()
    out["log_turnover_20d"] = np.log(out["turnover_med_20d"])

    # --- Intraday vs overnight ---------------------------------------------
    # Overnight return: yesterday's close -> today's open (news arrives overnight).
    # Intraday return: today's open -> today's close (trading during market hours).
    # Retail and institutions behave differently in these two windows.
    out["overnight_5d"] = (open_ / close.shift(1) - 1).rolling(5).sum()
    out["intraday_5d"] = (close / open_ - 1).rolling(5).sum()

    # --- Label: the future return we want to predict -----------------------
    # shift(-HORIZON) looks FORWARD. This is the only place we do that.
    # We assume we trade at today's close and hold for HORIZON days.
    out["fwd_ret"] = close.shift(-config.HORIZON) / close - 1

    # How many days of history this stock has (for the eligibility filter)
    out["history_days"] = np.arange(1, len(g) + 1)
    return out


# ---------------------------------------------------------------------------
# 2b. Beta and market-neutral ("residual") label
# ---------------------------------------------------------------------------
def add_beta_and_residual(df: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """
    Beta = how much a stock moves when NIFTY moves 1%. A beta of 1.3 means the
    stock tends to move 1.3% for every 1% NIFTY move.

    If NIFTY rallies, high-beta stocks go up most. A model trained on raw
    returns would just learn "buy high beta" — that is market exposure, not
    skill. So we subtract the market part:
        resid_ret = fwd_ret - beta x (NIFTY's next-5-day return)
    and predict resid_ret instead. This is the "market-neutral" return.
    """
    # Yahoo's NIFTY series is missing ~20 days on which stocks did trade.
    # A single missing market day would make every 60-day rolling beta NaN for
    # the next 60 days. So we put NIFTY on the stocks' trading calendar and
    # carry the last known close forward over the gaps.
    calendar = pd.DatetimeIndex(sorted(df["date"].unique()), name="date")
    m = (market.set_index("date").sort_index()
         .reindex(calendar.union(market["date"])).ffill()
         .rename_axis("date").reset_index())
    m["mkt_ret_1d"] = m["nifty_close"].pct_change()
    m["mkt_fwd_ret"] = m["nifty_close"].shift(-config.HORIZON) / m["nifty_close"] - 1
    # Market regime info for later steps (known at close t, so no look-ahead)
    m["mkt_vol_20d"] = m["mkt_ret_1d"].rolling(20).std() * np.sqrt(252)
    df = df.merge(m[["date", "mkt_ret_1d", "mkt_fwd_ret", "mkt_vol_20d", "india_vix"]],
                  on="date", how="left")

    # Rolling beta per stock = cov(stock, market) / var(market) over 60 days,
    # using only past data.
    def rolling_beta(g):
        # min_periods: still compute beta if a few days in the window are missing
        min_obs = int(config.BETA_WINDOW * 0.75)
        cov = g["ret_1d"].rolling(config.BETA_WINDOW, min_periods=min_obs).cov(g["mkt_ret_1d"])
        var = g["mkt_ret_1d"].rolling(config.BETA_WINDOW, min_periods=min_obs).var()
        return cov / var

    df["beta_60d"] = df.groupby("ticker", group_keys=False).apply(rolling_beta)

    # The hedge beta: 1-year window, shrunk toward 1.0 (see config.BETA_SHRINK).
    def hedge_beta(g):
        w = config.HEDGE_BETA_WINDOW
        min_obs = int(w * 0.5)   # new listings get a beta after ~6 months
        cov = g["ret_1d"].rolling(w, min_periods=min_obs).cov(g["mkt_ret_1d"])
        var = g["mkt_ret_1d"].rolling(w, min_periods=min_obs).var()
        return config.BETA_SHRINK * (cov / var) + (1 - config.BETA_SHRINK) * 1.0

    df["beta_hedge"] = df.groupby("ticker", group_keys=False).apply(hedge_beta)
    df["resid_ret"] = df["fwd_ret"] - df["beta_hedge"] * df["mkt_fwd_ret"]
    return df


def sector_demean(values: pd.Series, df: pd.DataFrame) -> pd.Series:
    """
    Subtract the average of the stock's sector on the same date.

    After removing the market, a stock's residual return still contains its
    sector's move: when crude oil jumps, every oil marketer moves together.
    A stock-picking model should be rewarded for picking the best bank among
    banks, not for "banks had a good week", which is a sector bet.
    """
    return values - values.groupby([df["date"], df["sector"]]).transform("mean")


def neutralize(df: pd.DataFrame, cols: list[str], against: list[str]) -> pd.DataFrame:
    """
    Feature neutralization: on each date, regress every feature (across
    stocks) on the risk exposures `against` plus sector dummies, and keep the
    residual, i.e. the part of the feature that beta, size and sector
    cannot explain.

    Why: our first Ridge model quietly learned "buy low beta, sell high beta"
    because volatility, illiquidity and some momentum features are correlated
    with beta. After neutralization every input has zero correlation with beta,
    size and sector on every date, so no model can rebuild that hidden bet.

    The residuals are re-ranked to [-0.5, 0.5] so every feature keeps the same
    scale as before.
    """
    out = pd.DataFrame(index=df.index, columns=cols, dtype=float)
    sectors = pd.get_dummies(df["sector"]).astype(float)
    for date, idx in df.groupby("date").groups.items():
        X = np.column_stack([sectors.loc[idx].values, df.loc[idx, against].values])
        Y = df.loc[idx, cols].values
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        out.loc[idx, cols] = Y - X @ coef
    for c in cols:
        out[c] = cs_rank(out[c], df["date"])
    return out


# ---------------------------------------------------------------------------
# 2c. Cross-sectional ranking
# ---------------------------------------------------------------------------
def cs_rank(series: pd.Series, dates: pd.Series) -> pd.Series:
    """
    Rank values ACROSS STOCKS on each date and scale to [-0.5, 0.5].
    Lowest stock that day -> -0.5, highest -> +0.5, median -> 0.

    Why rank?
      * The whole market moves together. On a crash day every stock's 5-day
        return is negative. Ranking removes that common level so the model
        learns "which stocks beat the others", which is what a long-short
        portfolio profits from.
      * Ranks ignore outliers. A stock that jumped 40% on news gets rank 0.5,
        not a huge number that dominates a linear regression.
      * Every feature ends up on the same scale, so Ridge coefficients are
        directly comparable.
    """
    pct = series.groupby(dates).rank(pct=True)          # (0, 1]
    count = series.groupby(dates).transform("count")
    # rescale so min -> 0 and max -> 1 exactly, then shift to [-0.5, 0.5]
    scaled = (pct * count - 1) / (count - 1)
    return scaled - 0.5


# Alpha features: what the models are allowed to use (after neutralization).
FEATURES = [
    "ret_1d", "ret_5d", "ret_21d", "ret_63d", "ret_126d", "mom_12_1",
    "dist_52w_high", "vol_20d", "park_vol_20d", "amihud_20d", "volume_surge",
    "overnight_5d", "intraday_5d",
]
# Risk exposures: features are neutralized AGAINST these, and the models do
# not get them as inputs. Beta and size are risks we want to hedge, not bets.
RISKS = ["beta_hedge", "log_turnover_20d"]


def build() -> pd.DataFrame:
    prices = pd.read_parquet(config.PRICES_FILE).sort_values(["ticker", "date"])
    market = pd.read_parquet(config.MARKET_FILE)

    # 2a: per-stock features (groupby ticker so windows never cross stocks)
    ts = prices.groupby("ticker", group_keys=False).apply(time_series_features)
    df = pd.concat([prices[["date", "ticker", "sector", "close", "screen_close"]], ts], axis=1)

    # 2b: beta + market-neutral label
    df = add_beta_and_residual(df, market)

    # Eligibility filter: decide which stocks are "in the game" each day.
    # (i) In the point-in-time universe for that date (top 100 by past
    #     turnover, reselected monthly). Our defence against survivorship bias.
    # (ii) 1 year of history, enough recent liquidity, a known hedge beta.
    # (iii) Screen price of at least PRICE_FLOOR rupees.
    # We only rank among eligible stocks, otherwise excluded names distort ranks.
    universe = pd.read_parquet(config.UNIVERSE_FILE)
    df = df.merge(universe, on=["date", "ticker"], how="inner")
    eligible = (df["history_days"] >= config.MIN_HISTORY_DAYS) & \
               (df["turnover_med_20d"] >= config.MIN_MEDIAN_TURNOVER) & \
               (df["screen_close"] >= config.PRICE_FLOOR) & \
               df["beta_hedge"].notna()
    print(f"Price floor removes {(df['screen_close'] < config.PRICE_FLOOR).mean():.1%} "
          f"of universe rows")
    df = df[eligible].copy()
    print(f"Eligible rows: {len(df):,}  |  avg stocks per day: "
          f"{df.groupby('date').size().mean():.0f}")

    # Rank every feature and risk across stocks on each date. The raw ranks
    # are kept as x_* (useful to compare "before vs after neutralization").
    for col in FEATURES + RISKS:
        df[f"x_{col}"] = cs_rank(df[col], df["date"]).fillna(0.0)  # missing -> neutral 0

    # Neutralize the alpha features against beta, size and sector -> f_*
    neutral = neutralize(df, [f"x_{c}" for c in FEATURES], [f"x_{r}" for r in RISKS])
    for col in FEATURES:
        df[f"f_{col}"] = neutral[f"x_{col}"].fillna(0.0)

    # The label. resid_ret removes the market (with the shrunk 1-year beta);
    # alpha_ret also removes the stock's sector move that week. We train on
    # the rank of alpha_ret (robust to a few crazy returns, e.g. a stock
    # hitting circuits on news) and evaluate IC against alpha_ret itself.
    df["alpha_ret"] = sector_demean(df["resid_ret"], df)
    df["y_rank"] = cs_rank(df["alpha_ret"], df["date"])

    keep = (["date", "ticker", "sector", "close", "screen_close", "beta_60d", "beta_hedge",
             "turnover_med_20d", "india_vix", "mkt_vol_20d", "fwd_ret", "mkt_fwd_ret",
             "resid_ret", "alpha_ret", "y_rank"]
            + [f"x_{c}" for c in FEATURES + RISKS] + [f"f_{c}" for c in FEATURES])
    return df[keep].reset_index(drop=True)


if __name__ == "__main__":
    feats = build()
    feats.to_parquet(config.FEATURES_FILE, index=False)
    print(f"Saved {len(feats):,} rows -> {config.FEATURES_FILE}")

    # Sanity checks you should always look at
    print("\nDate range:", feats["date"].min().date(), "to", feats["date"].max().date())
    print("Ranked features should have mean ~0 and lie in [-0.5, 0.5]:")
    print(feats.filter(like="f_").describe().T[["mean", "min", "max"]].round(3))
    print("\nResidual return should have mean ~0 (market removed):")
    print(feats[["fwd_ret", "resid_ret", "alpha_ret"]].describe().round(4))

    # Check that neutralization worked: average daily correlation of each
    # feature with beta, before (x_) and after (f_). After should be ~0.
    def avg_corr(col):
        return feats.groupby("date")[[col, "x_beta_hedge"]].corr().xs(col, level=1)["x_beta_hedge"].mean()
    check = pd.DataFrame({c: {"corr with beta, before": avg_corr(f"x_{c}"),
                              "corr with beta, after": avg_corr(f"f_{c}")} for c in FEATURES}).T
    print("\nNeutralization check:")
    print(check.round(3).to_string())
