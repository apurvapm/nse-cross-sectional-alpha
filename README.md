# NSE Cross-Sectional Alpha Pipeline: a step-by-step build

A final-year project that predicts which NSE large-cap stocks will beat the
others over the next week, using linear models first and gradient-boosted
trees later, then turns those predictions into a cost-aware portfolio.

This file is your guide. Read a section, then open the matching `.py` file and
type it out yourself. Every function has comments explaining the finance idea
behind it.

---

## The roadmap (simple first, complexity added one layer at a time)

| Part | Step | What you build | New idea you learn |
|---|---|---|---|
| **1** | 1 | Download + clean prices | OHLCV, adjusted prices, survivorship bias |
| **1** | 2 | Features + label | Look-ahead bias, beta, market-neutral returns, cross-sectional ranking |
| **1** | 3 | Ridge baseline + evaluation | Walk-forward testing, purging, IC / Rank IC / ICIR, deciles, long-short Sharpe |
| 2 | 4 | LightGBM alone | Shallow regularized trees, purged K-fold for tuning |
| 2 | 5 | Hybrid: Ridge, then LightGBM on Ridge's residuals | Why trees overfit linear trends; residual boosting |
| 2 | 6 | Regime awareness (India VIX) | High-vol vs low-vol regimes, ablation study |
| 3 | 7 | Realistic Indian costs | STT, stamp duty, exchange fees, slippage, turnover, net Sharpe |
| 3 | 8 | Portfolio optimizer (cvxpy) | Risk model (Ledoit-Wolf), position caps, sector neutrality, L1 turnover penalty |
| 3 | 9 | Robustness + write-up | Point-in-time universe, delivery % from NSE bhavcopy, Deflated Sharpe |

**This drop is Part 1 (Steps 1 to 3).** After it you will have a complete,
honest research loop: data, features, a model, and the metrics an
interviewer will ask about. Everything after this plugs into the same loop.

What we're deliberately skipping for a UG project: tick/intraday data,
fundamental (balance sheet) data, and a full commercial risk model. None of
these are needed to make the project stand out.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python step1_download_data.py            # ~3 minutes, needs internet
python step1b_point_in_time_universe.py  # ~10 seconds
python step2_build_features.py           # ~10 seconds
python step3_baseline_ridge.py   # ~30 seconds
```

Files are organised like this:

```
config.py                  every setting (dates, candidate list, horizon, thresholds)
step1_download_data.py     -> data/prices.parquet, data/market.parquet
step1b_point_in_time_universe.py -> data/universe.parquet (who was tradable on each date)
step2_build_features.py    -> data/features.parquet
step3_baseline_ridge.py    -> outputs/ (predictions, IC table, 2 charts)
```

---

## Finance in 5 minutes (just what you need for Part 1)

- **Return**: `price_today / price_before - 1`. A return of 0.02 is 2%.
- **bps (basis points)**: 1 bp = 0.01%. Quants talk about small edges in bps.
- **Long / short**: long = you own the stock and profit if it rises. Short =
  you profit if it falls. A **long-short** portfolio does both in equal
  amounts, so if the whole market drops it roughly cancels out.
- **Alpha**: the part of a return that comes from picking the right stock,
  not from the market going up. That's what we try to predict.
- **Beta**: how strongly a stock follows the market. Beta 1.5 means "moves
  1.5% when NIFTY moves 1%".
- **Cross-sectional**: comparing *many stocks on the same date*. We don't ask
  "will RELIANCE go up?"; we ask "will RELIANCE beat the other 90 stocks?".
  That question is much more predictable, and it's what desks trade.
- **Sharpe ratio**: average return divided by its volatility, annualized.
  Above 1 (net of costs) is good; above 3 on daily stock data usually means a
  bug.

---

## Step 1: Data (`step1_download_data.py`)

**What it does.** Loops over the ~180 stocks in `config.CANDIDATES`, downloads
daily OHLCV from Yahoo Finance (`SYMBOL.NS`), cleans it, and stacks it into
one "long" table: one row per (date, ticker). It also downloads NIFTY 50
(`^NSEI`) as "the market" and India VIX for later.

**Things to understand while typing it:**

1. **`auto_adjust=True`**: when a company splits its stock 1:5 the price
   drops 80% overnight, but nobody lost money. Adjusted prices fix history so
   splits and dividends don't look like crashes.
2. **Cleaning rules** in `clean_prices()`: drop zero-volume days (no trading
   means no tradable price), drop impossible bars (high below close), and
   sort by ticker and date, since every rolling window depends on that order.
3. **Survivorship bias** (read the warning in `config.py`): a list of
   today's big companies is a list of winners. In 2015 nobody knew TRENT would
   20x. The candidate list is therefore broad (~180 names, including fallen
   ones like RCOM, UNITECH, SUZLON, YESBANK), and Step 1b decides who was
   tradable on each date using only past data.
   *Mentioning this unprompted in an interview is a strong signal.*
4. **Demergers and bad ticks.** Yahoo adjusts for splits and dividends but
   not reliably for demergers. Vedanta (Apr 2026) shows a fake -65% day,
   Tata Motors (Oct 2025) -40%. `config.PRICE_FIXES` lists these, and
   `apply_price_fixes()` rescales the history before each date so the fake
   jump disappears. They were found by listing every one-day move above 30%
   and checking the news for each. Dates where Yahoo has only one or two
   stocks ("ghost" dates) are dropped too.

---

## Step 1b: Point-in-time universe (`step1b_point_in_time_universe.py`)

**The rule.** On the first trading day of each month, rank every candidate
by its median daily traded value (₹) over the previous ~3 months, and keep
the top 100. That set is the universe until the next month. Because the
rule only uses the past, a stock enters when it actually became big and
leaves when it shrank.

**What the output shows.** Only ~85 of today's ~125 yearly members were in
the universe in 2016. Names like RCOM, UNITECH, SUNTV and TATACOMM were
tradable then and are not now. That gap is the survivorship bias we removed.

**What is still missing (say this in an interview).** Companies that were
delisted after a merger or bankruptcy (HDFC Ltd, Ranbaxy, Cairn, IDFC,
DHFL, ...) have no Yahoo history, so they are absent. They are listed in
`config.DELISTED_NOT_AVAILABLE`. A paid data source or NSE bhavcopy archives
would close this gap.

**Why turnover, not market cap?** Free data has no historical share counts,
so market cap isn't available point-in-time. Turnover is, and it is what
matters for a strategy anyway: you can only trade what is liquid.

**Check yourself:** open the data in a notebook and plot RELIANCE's close.
Does 2020's COVID crash show up? Are there any sudden 50% jumps that look like
an unadjusted split?

---

## Step 2: Features and label (`step2_build_features.py`)

This is the most important file in the project. Models are only as good as
their inputs, and most bugs in quant research are look-ahead bugs here.

### 2a. Features (per stock, looking only backward)

| Feature | Formula (in words) | Why it might predict |
|---|---|---|
| `ret_1d`, `ret_5d` | last 1 / 5 day return | Short-term **reversal**: big recent moves partly undo |
| `ret_21d` ... `ret_126d`, `mom_12_1` | 1 to 12 month returns | **Momentum**: medium-term winners keep winning |
| `dist_52w_high` | how far below the 1-year high | Investors anchor to the 52-week high |
| `vol_20d`, `park_vol_20d` | daily-return wiggle; high-low range | **Low-volatility anomaly**: calm stocks do better than their risk suggests |
| `amihud_20d` | price move per rupee traded | Illiquid stocks carry a premium (and risk) |
| `volume_surge` | today's volume / 20-day average | Attention and news flow |
| `log_turnover_20d` | size of daily trading in ₹ | Size / liquidity effect |
| `overnight_5d`, `intraday_5d` | close-to-open vs open-to-close returns | Overnight news vs daytime trading behave differently |
| `beta_60d` | sensitivity to NIFTY | Low-beta anomaly |

The golden rule: features use `rolling(...)` and `shift(+k)` (past only).
**Only the label uses `shift(-k)` (the future).** Whenever you add a
feature, ask: "could I have computed this at 3:30 pm on day t?"

### 2b. The label: market-neutral 5-day return

`fwd_ret` = return from today's close to the close 5 trading days later.
But if NIFTY rallies, high-beta stocks win regardless of skill. So we
subtract the market part:

```
resid_ret = fwd_ret - beta_60d * (NIFTY's next-5-day return)
```

and try to predict `resid_ret`. Otherwise the model would just learn "buy
high beta in bull markets", which isn't alpha.

### 2c. Cross-sectional ranking into [-0.5, 0.5]

On each date, every feature is ranked across stocks: worst = -0.5, best =
+0.5. This (1) removes the "whole market moved" effect, (2) neutralizes
outliers like a 40% news jump, and (3) puts every feature on the same scale.
The training target `y_rank` is the rank of `resid_ret`.

### 2d. Eligibility filter

A stock only enters the ranking on a date if it is in that date's
point-in-time universe (Step 1b), has 1 year of history, and a 20-day median
turnover of at least ₹10 crore. You can't trade what you can't fill.

**A bug we fixed here.** Yahoo's NIFTY series is missing ~20 days on which
stocks traded. One missing market day made every 60-day rolling beta NaN
for the next 60 days, so ~25% of labels were silently missing in some
years. NIFTY is now put on the stocks' calendar with the last close carried
forward.

**Check yourself:** the script prints the ranked features' min/max/mean (they
should be -0.5 / 0.5 / ~0) and shows that `resid_ret` has a mean near 0
while `fwd_ret` doesn't.

---

## Step 3: First model and honest evaluation (`step3_baseline_ridge.py`)

Step 3 now uses two shared modules that every later model also uses:

- `validation.py`: walk-forward folds, purge, embargo, and the **vault**.
- `backtest.py`: IC metrics, deciles, and the long-short backtest with
  beta neutrality, turnover and rough costs.

### 3a. Walk-forward with purge, embargo and a locked vault

```
fold 2016: train 2011-01-01 ... 2015-12-16  | gap 10 days |  test 2016
fold 2017: train 2012-01-01 ... 2016-12-16  | gap 10 days |  test 2017
...
fold 2023: train 2018-01-01 ... 2022-12-16  | gap 10 days |  test 2023
VAULT 2024-01-01 onward: never touched until the final run in Part 3
```

- **Purge** (5 days): a label on 28 Dec uses prices from early January,
  which belongs to the test year, so those training days go.
- **Embargo** (5 more days): features like 5-day and 20-day returns overlap
  from day to day, so the last training days look almost identical to the
  first test days. A gap stops that similarity from flattering the score.
- **Vault**: every decision you make while looking at a period (features,
  hyperparameters, regime rules, cost settings) quietly fits to that period.
  The only honest test is one you look at once, at the end.
  `validation.dev_data()` removes the vault, and `make_folds()` raises an
  error if a fold would test inside it.

### 3b. Ridge regression

Linear regression plus a penalty on big coefficients (`alpha`). The script
prints the last fold's coefficients. A negative weight on `f_ret_5d` means
"last week's losers tend to win next week" (reversal).

### 3c. Signal metrics

| Metric | Meaning | What "good" looks like |
|---|---|---|
| **IC / Rank IC** | correlation between prediction and realized residual return, across stocks, each day | 0.02 to 0.05 average |
| **ICIR** | mean(IC) / std(IC): how *consistent* the signal is | higher = steadier |
| **t-stat** | on every 5th day only, because overlapping labels make daily ICs dependent | above 2 |
| **Deciles** | average return of 10 buckets sorted by prediction | a staircase from 1 to 10 |

### 3d. The long-short portfolio: beta neutrality and costs

Every 5 days: long the top 10%, short the bottom 10%, hold 5 days.

- **Raw** version: equal rupees long and short (dollar neutral).
- **Beta-neutral** version: weights projected so that `sum(w) = 0` AND
  `sum(w x beta) = 0`:
  `w = w_raw - B (B'B)^-1 B' w_raw` with `B = [1, beta]`.
  Without this, a model that likes low-beta stocks is secretly short the
  market. That is exactly what happened to our Ridge (see `RESULTS_LOG.md`).
- **Turnover** = sum of |w_new - w_old|. **Cost** = turnover x 15 bps.
  The script also prints net Sharpe at 0-30 bps and the **break-even cost**,
  the cost at which the strategy stops making money.

### 3e. Neutralization (what turned the baseline around)

- The label is `alpha_ret`: the 5-day return minus a shrunk 1-year beta x
  NIFTY, minus the stock's sector average that week.
- Every feature is neutralized against beta, size and sector on each date
  (`neutralize()` in the feature script). Beta and size are risks to hedge,
  not inputs to bet on.
- Stocks with a screen price below ₹20 are excluded (tick size makes them
  expensive to trade).
- `experiments/ablation_neutralization.py` switches each fix on one at a
  time. Feature neutralization takes the hedged Ridge from a gross Sharpe of
  0.55 to 1.39 while its IC barely moves.

**Read `RESULTS_LOG.md` after running.** It records every result so far,
including the ones that went wrong and why.

---

## Notes on what was tested

Everything here has been run end to end on live Yahoo Finance data
(183 candidates, 2010 to Dec 2026). Results are in `RESULTS_LOG.md`.
If a ticker fails to download, Step 1 skips it and records it in
`data/download_failures.csv`.
