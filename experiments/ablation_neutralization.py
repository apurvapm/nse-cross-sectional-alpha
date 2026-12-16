"""
Which of the Stage 2b fixes actually mattered?

Re-runs the Ridge baseline with each fix switched on one at a time, all on the
same development folds, and scores the beta-neutral long-short:

  features   x_* = plain cross-sectional ranks   f_* = neutralized to beta, size, sector
  label      resid_ret = market removed           alpha_ret = market and sector removed

The price floor and the shrunk hedge beta are part of the feature file
itself, so they are on in every row here.

Run from the project folder:  python experiments/ablation_neutralization.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.linear_model import Ridge

import backtest as bt
import config
from validation import walk_forward

ALPHA_FEATURES = ["ret_1d", "ret_5d", "ret_21d", "ret_63d", "ret_126d", "mom_12_1",
                  "dist_52w_high", "vol_20d", "park_vol_20d", "amihud_20d",
                  "volume_surge", "overnight_5d", "intraday_5d"]


def run(df, prefix, label, with_risks):
    cols = [f"{prefix}_{c}" for c in ALPHA_FEATURES]
    if with_risks:   # the original setup also fed beta and size to the model
        cols += ["x_beta_hedge", "x_log_turnover_20d"]
    data = df.copy()
    data["y_rank"] = data.groupby("date")[label].rank(pct=True) - 0.5

    def fit_predict(train, test):
        return Ridge(alpha=1.0).fit(train[cols], train["y_rank"]).predict(test[cols])

    preds = walk_forward(data, fit_predict, verbose=False)
    ic = bt.ic_summary(bt.daily_ic(preds, "pred", target="alpha_ret"))
    port = bt.long_short_backtest(preds, "pred", neutral="beta")
    s = bt.portfolio_summary(port)
    return {"Rank IC (vs alpha_ret)": ic["mean_RankIC"], "t-stat": ic["t_stat"],
            "gross Sharpe": s["sharpe_gross"], "net Sharpe @15bps": s["sharpe_net"],
            "turnover": s["turnover_per_rebal"], "realized beta": s["realized_beta"]}


if __name__ == "__main__":
    df = pd.read_parquet(config.FEATURES_FILE)
    variants = {
        "A. raw ranks + beta/size as inputs, market-only label": ("x", "resid_ret", True),
        "B. raw ranks, no beta/size inputs, market-only label": ("x", "resid_ret", False),
        "C. raw ranks, market+sector label": ("x", "alpha_ret", False),
        "D. neutralized features, market-only label": ("f", "resid_ret", False),
        "E. neutralized features, market+sector label (final)": ("f", "alpha_ret", False),
    }
    rows = {name: run(df, *args) for name, args in variants.items()}
    table = pd.DataFrame(rows).T
    pd.set_option("display.width", 200)
    print(table.round(3).to_string())
    table.to_csv(config.OUTPUT_DIR / "ablation_neutralization.csv")
