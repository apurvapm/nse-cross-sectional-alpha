"""
STEP 3 — First model: Ridge regression, tested with purged + embargoed
walk-forward validation on the DEVELOPMENT period only (2016-2023), and judged
both as a signal (IC) and as a tradable long-short portfolio after rough costs.

What this script produces
-------------------------
outputs/step3_predictions.parquet   out-of-sample predictions (dev period only)
outputs/step3_summary.csv           IC + portfolio numbers for each signal
outputs/step3_ic_by_year.csv        Rank IC per year for each signal
outputs/step3_cost_sensitivity.csv  net Sharpe at different cost levels
outputs/step3_deciles.png           avg residual return by prediction decile
outputs/step3_long_short.png        cumulative net return, raw vs beta-neutral

Key ideas
---------
* Walk-forward + purge + embargo + vault: see validation.py.
* Two versions of the long-short portfolio, to show a classic trap:
    raw          top decile minus bottom decile, dollar neutral only
    beta-neutral same, then projected so that sum(w x beta) = 0
  Our Ridge model likes low-beta stocks, so the raw version is secretly
  short the market. In a rising market that loses money even though the
  IC is positive. The beta-neutral version removes that hidden bet.
* Rough costs: every rupee traded costs ROUGH_COST_BPS. A signal that only
  works before costs is not a signal you can trade.

Run:  python step3_baseline_ridge.py
"""

import matplotlib
matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import backtest as bt
import config
from validation import walk_forward

RIDGE_ALPHA = 1.0
FEATURE_COLS = None  # filled in main from the data file


def ridge_fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """
    Ridge = linear regression + a penalty (alpha) on large coefficients.
    Financial data is very noisy; the penalty stops the model from trusting
    any single feature too much.
    """
    model = Ridge(alpha=RIDGE_ALPHA)
    model.fit(train[FEATURE_COLS], train["y_rank"])
    ridge_fit_predict.last_model = model   # kept so we can print coefficients
    return model.predict(test[FEATURE_COLS])


def evaluate(preds: pd.DataFrame, signals: list[str]):
    """Score every signal: IC numbers, raw and beta-neutral long-short, costs."""
    rows, yearly, cost_rows, curves = [], {}, [], {}
    for s in signals:
        ic = bt.daily_ic(preds, s)
        yearly[s] = ic["rank_ic"].groupby(ic.index.year).mean()
        for neutral in (False, True):
            port = bt.long_short_backtest(preds, s, beta_neutral=neutral)
            kind = "beta-neutral" if neutral else "raw"
            row = {"signal": s, "portfolio": kind}
            row.update(bt.ic_summary(ic))
            row.update(bt.portfolio_summary(port))
            row["breakeven_cost_bps"] = bt.breakeven_cost_bps(port)
            rows.append(row)
            curves[f"{s} | {kind}"] = port["net"]
            # Net Sharpe at several cost levels (cost is linear in turnover)
            for c in config.COST_GRID_BPS:
                net = port["gross"] - port["turnover"] * c / 1e4
                cost_rows.append({"portfolio": f"{s} | {kind}", "cost_bps": c,
                                  "sharpe_net": bt.sharpe(net)})
    summary = pd.DataFrame(rows).set_index(["signal", "portfolio"])
    by_year = pd.DataFrame(yearly)
    by_year.index.name = "year"
    costs = pd.DataFrame(cost_rows).pivot(index="portfolio", columns="cost_bps",
                                          values="sharpe_net")
    return summary, by_year, costs, curves


if __name__ == "__main__":
    df = pd.read_parquet(config.FEATURES_FILE)
    FEATURE_COLS = [c for c in df.columns if c.startswith("f_")]

    print(f"Walk-forward Ridge on the development period (vault starts {config.VAULT_START}):")
    preds = walk_forward(df, ridge_fit_predict)
    preds.to_parquet(config.OUTPUT_DIR / "step3_predictions.parquet", index=False)

    coefs = pd.Series(ridge_fit_predict.last_model.coef_, index=FEATURE_COLS).sort_values()
    print("\nRidge coefficients (last fold). Positive = higher rank -> higher future return:")
    print(coefs.round(4).to_string())

    # Two one-line signals as baselines: does the model beat "just momentum"
    # or "just reversal"?
    preds["ridge"] = preds["pred"]
    preds["momentum_only"] = preds["f_mom_12_1"]
    preds["reversal_only"] = -preds["f_ret_5d"]   # bet that last week's losers bounce
    signals = ["ridge", "momentum_only", "reversal_only"]

    summary, by_year, costs, curves = evaluate(preds, signals)
    summary.to_csv(config.OUTPUT_DIR / "step3_summary.csv")
    by_year.to_csv(config.OUTPUT_DIR / "step3_ic_by_year.csv")
    costs.to_csv(config.OUTPUT_DIR / "step3_cost_sensitivity.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\n=== Development period {preds['date'].min().date()} -> "
          f"{preds['date'].max().date()}, cost {config.ROUGH_COST_BPS} bps one way ===")
    print(summary.round(4).T.to_string())
    print("\nMean Rank IC by year:")
    print(by_year.round(4).to_string())
    print("\nNet Sharpe at different one-way costs (bps):")
    print(costs.round(2).to_string())

    # --- Charts --------------------------------------------------------------
    dec = bt.decile_returns(preds, "ridge") * 1e4  # basis points
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(dec.index, dec.values, color=["#c0504d" if v < 0 else "#4f81bd" for v in dec])
    ax.set_xlabel("Prediction decile (1 = most bearish, 10 = most bullish)")
    ax.set_ylabel("Avg next-5-day residual return (bps)")
    ax.set_title("Ridge: decile monotonicity (dev period, out-of-sample)")
    ax.set_xticks(range(1, 11))
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "step3_deciles.png", dpi=120)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for label, net in curves.items():
        style = "-" if "beta-neutral" in label else ":"
        ax.plot(net.index, net.cumsum(), style,
                label=f"{label} (net Sharpe {bt.sharpe(net):.2f})")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("Cumulative net return (sum of 5-day returns)")
    ax.set_title(f"Top minus bottom decile, after {config.ROUGH_COST_BPS} bps costs (dev period)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "step3_long_short.png", dpi=120)
    print(f"\nCharts saved in {config.OUTPUT_DIR}")
