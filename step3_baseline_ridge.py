"""
STEP 3 — First model: Ridge regression, tested with walk-forward validation,
and judged with the metrics quant desks actually use (IC, deciles, long-short).

What this script produces
-------------------------
outputs/step3_predictions.parquet   out-of-sample predictions for every (date, ticker)
outputs/step3_ic_by_year.csv        IC per year for each signal
outputs/step3_deciles.png           average next-5-day return by prediction decile
outputs/step3_long_short.png        cumulative return of top-decile minus bottom-decile

Key ideas
---------
* Out-of-sample: a model is only judged on dates it never saw in training.
* Walk-forward: we pretend to live through history. On 1 Jan 2018 we train on
  2014-2017 and predict 2018. On 1 Jan 2019 we retrain on 2015-2018 and
  predict 2019. And so on. This is the honest way to backtest.
* Purging: our label on date t uses prices up to t+5. So the last 5 training
  days have labels that peek into the first days of the test year. We drop
  ("purge") them from training. Without this, information leaks.

Run:  python step3_baseline_ridge.py
"""

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import config

FEATURE_COLS = None  # filled in main() from the data file


# ---------------------------------------------------------------------------
# 3a. Walk-forward training
# ---------------------------------------------------------------------------
def walk_forward_ridge(df: pd.DataFrame, alpha: float = 1.0) -> pd.DataFrame:
    """Train one Ridge per test year on the previous TRAIN_YEARS years."""
    all_dates = np.sort(df["date"].unique())
    last_year = pd.Timestamp(all_dates[-1]).year
    preds = []

    for test_year in range(config.FIRST_TEST_YEAR, last_year + 1):
        test_start = pd.Timestamp(f"{test_year}-01-01")
        test_end = pd.Timestamp(f"{test_year + 1}-01-01")
        train_start = pd.Timestamp(f"{test_year - config.TRAIN_YEARS}-01-01")

        # Purge: find the last HORIZON trading dates before the test year and
        # exclude them, because their 5-day labels overlap the test period.
        dates_before_test = all_dates[all_dates < test_start]
        purge_from = dates_before_test[-config.HORIZON]

        train = df[(df["date"] >= train_start) & (df["date"] < purge_from)]
        train = train.dropna(subset=["y_rank"])
        test = df[(df["date"] >= test_start) & (df["date"] < test_end)]
        if train.empty or test.empty:
            continue

        # Ridge = linear regression + a penalty (alpha) on large coefficients.
        # Financial data is very noisy; the penalty stops the model from
        # trusting any single feature too much.
        model = Ridge(alpha=alpha)
        model.fit(train[FEATURE_COLS], train["y_rank"])

        out = test[["date", "ticker", "fwd_ret", "resid_ret"]].copy()
        out["pred"] = model.predict(test[FEATURE_COLS])
        preds.append(out)

        print(f"Test {test_year}: trained on {train['date'].min().date()} -> "
              f"{train['date'].max().date()} ({len(train):,} rows), "
              f"predicted {len(test):,} rows")

    # Coefficients of the LAST model: a quick, readable view of what it learned
    coefs = pd.Series(model.coef_, index=FEATURE_COLS).sort_values()
    print("\nRidge coefficients (last model). Positive = higher rank -> higher "
          "future return:")
    print(coefs.round(4).to_string())
    return pd.concat(preds, ignore_index=True)


# ---------------------------------------------------------------------------
# 3b. Evaluation metrics
# ---------------------------------------------------------------------------
def daily_ic(df: pd.DataFrame, signal: str, target: str = "resid_ret") -> pd.DataFrame:
    """
    Information Coefficient (IC) = on each date, the correlation between our
    signal and the returns that actually happened, across all stocks.

    * IC (Pearson) uses raw values; Rank IC (Spearman) uses ranks and is
      robust to outliers. Desks usually quote Rank IC.
    * Typical good values are SMALL: a daily Rank IC of 0.02-0.05 that is
      stable over years is a real, tradable signal. Be suspicious of 0.2.
    """
    d = df.dropna(subset=[signal, target])
    def one_day(g):
        return pd.Series({
            "ic": g[signal].corr(g[target]),
            "rank_ic": g[signal].rank().corr(g[target].rank()),
        })
    return d.groupby("date")[[signal, target]].apply(one_day)


def summarize_ic(ic: pd.DataFrame, name: str) -> dict:
    """
    ICIR = mean(IC) / std(IC): how CONSISTENT the signal is. A small but
    steady IC beats a large but erratic one.

    t-stat: our 5-day labels overlap day to day, so consecutive daily ICs are
    not independent. To be honest we compute the t-stat on every 5th day only
    (non-overlapping). |t| > 2 is the usual "probably not luck" bar.
    """
    r = ic["rank_ic"].dropna()
    non_overlap = r.iloc[::config.HORIZON]
    return {
        "signal": name,
        "mean_IC": ic["ic"].mean(),
        "mean_RankIC": r.mean(),
        "RankICIR": r.mean() / r.std(),
        "t_stat": non_overlap.mean() / non_overlap.std() * np.sqrt(len(non_overlap)),
        "pct_days_positive": (r > 0).mean(),
    }


def decile_returns(df: pd.DataFrame, signal: str) -> pd.Series:
    """
    Each date, sort stocks into 10 equal buckets by the signal (decile 1 =
    lowest predictions, 10 = highest). Then average the realized residual
    return per bucket over all dates. A good signal shows a staircase:
    returns rising steadily from decile 1 to decile 10 ("monotonicity").
    """
    d = df.dropna(subset=[signal, "resid_ret"]).copy()
    d["decile"] = d.groupby("date")[signal].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False) + 1)
    return d.groupby("decile")["resid_ret"].mean()


def long_short_returns(df: pd.DataFrame, signal: str) -> pd.Series:
    """
    Simple strategy: every 5 days, buy the top-10% stocks and short the
    bottom-10% (equal weights), hold 5 days, repeat.
    Return of one period = avg fwd_ret(top) - avg fwd_ret(bottom).

    Because we are long and short equal amounts, the market's move mostly
    cancels out. NOTE: no transaction costs yet (that comes in a later step),
    so this is GROSS performance and too optimistic.
    """
    rebalance_dates = np.sort(df["date"].unique())[::config.HORIZON]
    d = df[df["date"].isin(rebalance_dates)].dropna(subset=[signal, "fwd_ret"])
    def one_period(g):
        lo, hi = g[signal].quantile([0.1, 0.9])
        return g.loc[g[signal] >= hi, "fwd_ret"].mean() - g.loc[g[signal] <= lo, "fwd_ret"].mean()
    return d.groupby("date")[[signal, "fwd_ret"]].apply(one_period)


def sharpe(period_returns: pd.Series) -> float:
    """Annualized Sharpe ratio = mean / std, scaled by sqrt(periods per year)."""
    periods_per_year = 252 / config.HORIZON
    return period_returns.mean() / period_returns.std() * np.sqrt(periods_per_year)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = pd.read_parquet(config.FEATURES_FILE)
    FEATURE_COLS = [c for c in df.columns if c.startswith("f_")]

    preds = walk_forward_ridge(df, alpha=1.0)
    preds.to_parquet(config.OUTPUT_DIR / "step3_predictions.parquet", index=False)

    # Compare the model with two classic single-factor signals, so we know if
    # the model adds anything over "just use momentum" or "just use reversal".
    preds = preds.merge(df[["date", "ticker", "f_mom_12_1", "f_ret_5d"]],
                        on=["date", "ticker"], how="left")
    preds["momentum_only"] = preds["f_mom_12_1"]
    preds["reversal_only"] = -preds["f_ret_5d"]   # bet that last week's losers bounce

    signals = ["pred", "momentum_only", "reversal_only"]
    rows, yearly = [], {}
    for s in signals:
        ic = daily_ic(preds, s)
        row = summarize_ic(ic, s)
        ls = long_short_returns(preds, s)
        row["LS_ann_return"] = ls.mean() * 252 / config.HORIZON
        row["LS_sharpe_gross"] = sharpe(ls)
        rows.append(row)
        yearly[s] = ic["rank_ic"].groupby(ic.index.year).mean()

    summary = pd.DataFrame(rows).set_index("signal")
    print("\n=== Out-of-sample summary ===")
    print(summary.round(4).to_string())

    by_year = pd.DataFrame(yearly)
    by_year.index.name = "year"
    by_year.to_csv(config.OUTPUT_DIR / "step3_ic_by_year.csv")
    print("\nMean Rank IC by year (is the signal stable over time?):")
    print(by_year.round(4).to_string())

    # --- Charts --------------------------------------------------------------
    dec = decile_returns(preds, "pred") * 1e4  # in basis points (1 bp = 0.01%)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(dec.index, dec.values, color=["#c0504d" if v < 0 else "#4f81bd" for v in dec])
    ax.set_xlabel("Prediction decile (1 = most bearish, 10 = most bullish)")
    ax.set_ylabel("Avg next-5-day residual return (bps)")
    ax.set_title("Ridge: decile monotonicity (out-of-sample)")
    ax.set_xticks(range(1, 11))
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "step3_deciles.png", dpi=120)

    fig, ax = plt.subplots(figsize=(8, 4))
    for s in signals:
        ls = long_short_returns(preds, s)
        ax.plot(ls.index, ls.cumsum(), label=f"{s} (Sharpe {sharpe(ls):.2f})")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("Cumulative return (sum of 5-day L/S returns)")
    ax.set_title("Top-decile minus bottom-decile, gross of costs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "step3_long_short.png", dpi=120)
    print(f"\nCharts saved in {config.OUTPUT_DIR}")
