"""
backtest.py — turn predictions into scores and simple portfolios.

Used by every step from step 3 onward, so every model is scored the same way.

Two kinds of evaluation
-----------------------
1. Signal quality (no portfolio): IC, Rank IC, t-stat, deciles.
   "Do higher predictions go with higher future returns?"
2. A simple tradable portfolio: buy the top 10%, short the bottom 10%,
   rebalance every HORIZON days, pay a rough cost on every rupee traded.
   "Could you actually make money from it?"

The portfolio part has one important twist: BETA NEUTRALITY (see
`neutral_weights`). Without it, a signal that likes low-beta stocks
becomes a hidden bet against the market.
"""

import numpy as np
import pandas as pd

import config

PERIODS_PER_YEAR = 252 / config.HORIZON


# ---------------------------------------------------------------------------
# 1. Signal quality
# ---------------------------------------------------------------------------
def daily_ic(df: pd.DataFrame, signal: str, target: str = "alpha_ret") -> pd.DataFrame:
    """
    Information Coefficient (IC) = on each date, the correlation between the
    signal and the returns that actually happened, across all stocks.
    Rank IC uses ranks (Spearman) and is robust to outliers; desks quote it.
    A steady daily Rank IC of 0.02-0.05 is a real signal. Be suspicious of 0.2.
    """
    d = df.dropna(subset=[signal, target])
    g = d.groupby("date")
    ic = g[[signal, target]].corr().xs(signal, level=1)[target]
    ranks = d[[signal, target]].groupby(d["date"]).rank()
    ranks["date"] = d["date"]
    rank_ic = ranks.groupby("date")[[signal, target]].corr().xs(signal, level=1)[target]
    return pd.DataFrame({"ic": ic, "rank_ic": rank_ic})


def ic_summary(ic: pd.DataFrame) -> dict:
    """
    mean Rank IC, ICIR (= mean / std, how CONSISTENT the signal is) and a
    t-stat. Our 5-day labels overlap day to day, so consecutive daily ICs are
    not independent: we compute the t-stat on every HORIZON-th day only.
    |t| > 2 is the usual "probably not luck" bar.
    """
    r = ic["rank_ic"].dropna()
    non_overlap = r.iloc[::config.HORIZON]
    return {
        "mean_IC": ic["ic"].mean(),
        "mean_RankIC": r.mean(),
        "RankICIR": r.mean() / r.std(),
        "t_stat": non_overlap.mean() / non_overlap.std() * np.sqrt(len(non_overlap)),
        "pct_days_IC_pos": (r > 0).mean(),
    }


def decile_returns(df: pd.DataFrame, signal: str, target: str = "alpha_ret") -> pd.Series:
    """
    Each date, sort stocks into 10 buckets by the signal (1 = lowest, 10 =
    highest) and average the realized return per bucket over all dates.
    A good signal shows a staircase rising from decile 1 to decile 10.
    """
    d = df.dropna(subset=[signal, target]).copy()
    d["decile"] = d.groupby("date")[signal].transform(
        lambda s: np.ceil(s.rank(method="first") / len(s) * 10))
    return d.groupby("decile")[target].mean()


# ---------------------------------------------------------------------------
# 2. Portfolio weights
# ---------------------------------------------------------------------------
def decile_weights(g: pd.DataFrame, signal: str) -> pd.Series:
    """
    Plain long-short: +1/n on each top-decile stock, -1/n on each
    bottom-decile stock. Long side sums to +1, short side to -1 (dollar
    neutral: as many rupees long as short).
    """
    lo, hi = g[signal].quantile([0.1, 0.9])
    w = pd.Series(0.0, index=g["ticker"].values)
    top = (g[signal] >= hi).values
    bot = (g[signal] <= lo).values
    w[top] = 1.0 / top.sum()
    w[bot] = -1.0 / bot.sum()
    return w


def neutral_weights(w_raw: pd.Series, beta: pd.Series,
                    sector: pd.Series | None = None) -> pd.Series:
    """
    Make a portfolio dollar neutral (sum of weights = 0) AND beta neutral
    (sum of weight x beta = 0), and optionally sector neutral (weights in
    every sector sum to 0), changing the raw weights as little as possible.

    Why: if the long side holds low-beta stocks and the short side high-beta
    stocks, the portfolio's beta is negative. In a rising market like India
    that loses money even when the stock picking is good.

    How (linear algebra): stack the constraints as columns of a matrix B,
    B = [1, beta] or [sector dummies, beta] (the dummies already add up to the
    column of ones). The closest weights to w_raw with B' w = 0 are the
    projection of w_raw onto the null space of B':
        w = w_raw - B (B'B)^-1 B' w_raw
    In words: subtract the part of w_raw that "looks like" the market (or a
    sector). The result holds small positions in many stocks, which is fine.
    Finally rescale so the long side is +1 again (gross exposure 2).
    """
    b = beta.reindex(w_raw.index)
    b = b.fillna(b.median()).values
    if sector is None:
        B = np.column_stack([np.ones(len(b)), b])
    else:
        dummies = pd.get_dummies(sector.reindex(w_raw.index)).astype(float).values
        B = np.column_stack([dummies, b])
    coef, *_ = np.linalg.lstsq(B, w_raw.values, rcond=None)
    w = w_raw.values - B @ coef
    long_total = w[w > 0].sum()
    return pd.Series(w / long_total, index=w_raw.index)


# ---------------------------------------------------------------------------
# 3. Long-short backtest with turnover and rough costs
# ---------------------------------------------------------------------------
def long_short_backtest(df: pd.DataFrame, signal: str, neutral: str = "beta",
                        cost_bps: float = config.ROUGH_COST_BPS) -> pd.DataFrame:
    """
    Every HORIZON trading days: build weights from the signal, hold them for
    HORIZON days, earn sum(w x fwd_ret), pay cost on what we traded.

    neutral = "none"         dollar neutral only (plain decile long-short)
              "beta"         + beta neutral (hedge beta = shrunk 1-year beta)
              "beta+sector"  + every sector's weights sum to zero

    Returns one row per rebalance date with:
      gross     return before costs
      turnover  sum |w_new - w_old|  (rupees traded per rupee of long book;
                a full replacement of both sides = 4.0)
      cost      turnover x cost_bps / 10,000
      net       gross - cost
      beta      ex-ante portfolio beta = sum(w x beta_hedge), ~0 when neutral
      mkt       NIFTY return over the same 5 days (to measure realized beta)
    """
    dates = np.sort(df["date"].unique())[::config.HORIZON]
    d = df[df["date"].isin(dates)].dropna(subset=[signal])
    rows, w_old = [], pd.Series(dtype=float)
    for date, g in d.groupby("date"):
        w = decile_weights(g, signal)
        beta = pd.Series(g["beta_hedge"].values, index=g["ticker"].values)
        sector = pd.Series(g["sector"].values, index=g["ticker"].values)
        if neutral == "beta":
            w = neutral_weights(w, beta)
        elif neutral == "beta+sector":
            w = neutral_weights(w, beta, sector)
        fwd = pd.Series(g["fwd_ret"].values, index=g["ticker"].values).fillna(0.0)
        # Turnover: compare with last period's weights (stocks that left the
        # universe are sold, new ones bought). Ignores price drift: simple.
        all_names = w.index.union(w_old.index)
        turnover = (w.reindex(all_names, fill_value=0) -
                    w_old.reindex(all_names, fill_value=0)).abs().sum()
        gross = (w * fwd).sum()
        cost = turnover * cost_bps / 1e4
        rows.append({"date": date, "gross": gross, "turnover": turnover, "cost": cost,
                     "net": gross - cost, "beta": (w * beta.fillna(beta.median())).sum(),
                     "mkt": g["mkt_fwd_ret"].iloc[0]})
        w_old = w
    return pd.DataFrame(rows).set_index("date")


def sharpe(r: pd.Series) -> float:
    """Annualized Sharpe = mean / std x sqrt(periods per year)."""
    return r.mean() / r.std() * np.sqrt(PERIODS_PER_YEAR)


def max_drawdown(r: pd.Series) -> float:
    """Worst peak-to-trough fall of the cumulative (summed) return curve."""
    curve = r.cumsum()
    return (curve - curve.cummax()).min()


def portfolio_summary(bt: pd.DataFrame) -> dict:
    """The numbers we report for every long-short backtest."""
    realized_beta = np.polyfit(bt["mkt"].fillna(0), bt["gross"], 1)[0]
    return {
        "ann_ret_gross": bt["gross"].mean() * PERIODS_PER_YEAR,
        "sharpe_gross": sharpe(bt["gross"]),
        "ann_ret_net": bt["net"].mean() * PERIODS_PER_YEAR,
        "sharpe_net": sharpe(bt["net"]),
        "max_dd_net": max_drawdown(bt["net"]),
        "turnover_per_rebal": bt["turnover"].iloc[1:].mean(),
        "avg_exante_beta": bt["beta"].mean(),
        "realized_beta": realized_beta,
    }


def breakeven_cost_bps(bt: pd.DataFrame) -> float:
    """One-way cost (bps) at which the strategy's net return falls to zero."""
    return bt["gross"].mean() / bt["turnover"].iloc[1:].mean() * 1e4
