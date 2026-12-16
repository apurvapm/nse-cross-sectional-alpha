# Results log

Every experiment, in order, including the ones that went wrong. Numbers are
never edited after the fact; a fix gets a new entry. This is the record you
walk an interviewer through, and it is also what a Deflated Sharpe ratio
needs at the end (how many things did we try?).

Conventions: Rank IC is the daily Spearman correlation between the signal and
the next-5-day residual return. Long-short (L/S) = top decile minus bottom
decile, rebalanced every 5 trading days. Sharpe is annualized. "bps/wk" =
basis points per 5-day period.

---

## Entry 1: Ridge before any Stage 2 fixes (Stage 1 code)

- Universe: point-in-time top 100 by turnover. Folds: test years 2018-2026,
  4-year training window, purge of 5 days, **no embargo, no vault**.
- Ridge (alpha = 1) on 15 ranked features.

| Signal | Rank IC | t-stat | L/S gross Sharpe (raw fwd returns) |
|---|---|---|---|
| Ridge | 0.037 | 3.83 | -0.12 |
| Momentum 12-1 only | 0.018 | 2.03 | 0.56 |
| Reversal 5d only | 0.017 | 2.08 | 0.23 |

**Finding:** positive IC but losing L/S. The top decile's average 60-day beta
was ~1.0 lower than the bottom decile's, so the dollar-neutral L/S was
roughly net short 1.0 beta in a rising market. Scored on residual returns
instead, the L/S Sharpe was 0.29.

**Vault note (honesty):** this run, and one accidental re-run of the old
script during Stage 2, printed Ridge's yearly IC for 2024-2026 (0.039, 0.023,
-0.008). No modelling choice has been or will be based on those numbers.
From Stage 2 on, no script prints anything from the vault.

---

## Entry 2: Stage 2a — vault, embargo, beta-neutral L/S, rough costs

- Vault: everything from 2024-01-01 locked. Dev folds: test years 2016-2023,
  5-year rolling training window, gap = 5-day purge + 5-day embargo.
- Costs: 15 bps one way on every rupee traded.
- Two L/S versions: **raw** (dollar neutral only) and **beta-neutral**
  (weights projected onto the null space of [1, beta], so sum(w) = 0 and
  sum(w x beta) = 0).

| Signal | Rank IC | t-stat | Version | Gross Sharpe | Net Sharpe | Turnover / rebalance | Ex-ante beta | Realized beta | Break-even cost |
|---|---|---|---|---|---|---|---|---|---|
| Ridge | 0.050 | 4.82 | raw | -0.03 | -0.67 | 2.16 | -1.09 | -0.44 | n/a |
| Ridge | 0.050 | 4.82 | beta-neutral | 0.38 | -0.66 | 1.88 | 0.00 | 0.09 | 5 bps |
| Momentum 12-1 | 0.029 | 2.82 | raw | 0.32 | 0.17 | 0.59 | -0.11 | -0.15 | 31 bps |
| Momentum 12-1 | 0.029 | 2.82 | beta-neutral | 0.32 | 0.05 | 0.75 | 0.00 | 0.03 | 18 bps |
| Reversal 5d | 0.019 | 2.12 | raw | -0.29 | -1.44 | 3.51 | 0.02 | 0.15 | n/a |
| Reversal 5d | 0.019 | 2.12 | beta-neutral | -0.19 | -1.55 | 3.30 | 0.00 | -0.01 | n/a |

(Turnover is measured with the long side = 1 and the short side = 1, so
replacing the whole book is 4.0. Ridge replaces about half of it every week.)

**Findings**
1. **Beta neutrality fixes the sign, not the size.** Projecting out beta
   turns Ridge's gross Sharpe from -0.03 to 0.38 and realized beta from -0.44
   to 0.09.
2. **Costs kill it.** Ridge trades ~1.9 units per week. At 15 bps that is
   ~28 bps of cost against ~10 bps of gross return. Break-even cost is only
   5 bps. Momentum trades 3x less and is the only signal positive after costs.
3. **Reversal has a positive IC but a negative L/S.** The extreme deciles
   behave differently from the middle: the biggest losers (often distressed
   names) keep falling, which the rank-based IC barely notices but an
   equal-weight decile portfolio feels fully. IC alone is not enough.
4. **The residual label is contaminated by noisy betas (the deeper bug).**
   If you hold Ridge's raw deciles and hedge with NIFTY futures using the
   60-day beta, you earn 29.8 bps/wk (Sharpe 0.59), which looks great. But
   that portfolio's *realized* beta is +0.49: the 60-day beta is noisy, so
   "low beta" stocks really have higher beta than estimated (and vice versa),
   and hedging with the noisy number over-hedges. Part of what Ridge learned
   is "where the beta estimate is wrong", which is market exposure, not alpha.
   With a shrunk beta (0.67 x beta + 0.33) the same hedge earns 19.5 bps/wk
   with realized beta 0.18. Stage 2b fixes the label and the features.
