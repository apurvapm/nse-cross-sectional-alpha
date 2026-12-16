"""
config.py — every setting for the project lives here.

Keeping settings in ONE file means that when you change, say, the start date
or the cost assumption, every step of the pipeline sees the same value.
"""

from pathlib import Path

# ----------------------------------------------------------------------------
# Folders
# ----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"        # raw + processed data files
OUTPUT_DIR = PROJECT_DIR / "outputs"   # charts and result tables
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

PRICES_FILE = DATA_DIR / "prices.parquet"       # written by step 1
MARKET_FILE = DATA_DIR / "market.parquet"       # NIFTY 50 + India VIX, step 1
FEATURES_FILE = DATA_DIR / "features.parquet"   # written by step 2

# ----------------------------------------------------------------------------
# Dates
# ----------------------------------------------------------------------------
# 2010 start: 1 year of warm-up for 252-day features, then enough years for
# the walk-forward training windows before the first test year.
START_DATE = "2010-01-01"
END_DATE = None             # None = up to today

# ----------------------------------------------------------------------------
# Universe, part 1: the CANDIDATE list (who we download)
# ----------------------------------------------------------------------------
# Yahoo Finance uses the NSE symbol + ".NS" (e.g. RELIANCE -> RELIANCE.NS).
#
# SURVIVORSHIP BIAS, and how we handle it
# A list of companies that are big *today* is a list of winners. In 2015 you
# could not have known that TRENT or BEL would become large caps, so a
# backtest that only trades today's large caps quietly "knows the future".
#
# Our fix has two parts:
#  1. This candidate list is deliberately BROAD (~170 names): today's large
#     caps, plus companies that WERE large or popular earlier and later shrank
#     or collapsed (YESBANK, RCOM, UNITECH, SUZLON, IDEA, GMR, Adani Power ...),
#     plus mid caps that could have grown into the top 100.
#  2. We never trade the whole list. step1b_point_in_time_universe.py picks,
#     each month, the 100 most-traded stocks using ONLY past turnover. A stock
#     enters the universe when it became big, and drops out when it shrank,
#     exactly as a trader at that time would have seen it.
#
# What we still cannot fix with free data: companies that were DELISTED
# (merged or went bust) have no history on Yahoo. See DELISTED_NOT_AVAILABLE
# below. This is a known, documented limitation.
#
# The sector tag is used later for sector-neutral portfolios.
CANDIDATES = {
    # Banks & financials
    "HDFCBANK": "Financials", "ICICIBANK": "Financials", "KOTAKBANK": "Financials",
    "AXISBANK": "Financials", "SBIN": "Financials", "INDUSINDBK": "Financials",
    "BANKBARODA": "Financials", "PNB": "Financials", "CANBK": "Financials",
    "YESBANK": "Financials", "BAJFINANCE": "Financials", "BAJAJFINSV": "Financials",
    "CHOLAFIN": "Financials", "SHRIRAMFIN": "Financials", "MUTHOOTFIN": "Financials",
    "HDFCLIFE": "Financials", "SBILIFE": "Financials", "ICICIPRULI": "Financials",
    "ICICIGI": "Financials", "PFC": "Financials", "RECLTD": "Financials",
    "IDFCFIRSTB": "Financials", "BANDHANBNK": "Financials", "FEDERALBNK": "Financials",
    "AUBANK": "Financials", "RBLBANK": "Financials", "IDBI": "Financials",
    "BANKINDIA": "Financials", "UNIONBANK": "Financials", "IOB": "Financials",
    "LICHSGFIN": "Financials", "SAMMAANCAP": "Financials", "MANAPPURAM": "Financials",
    "LTF": "Financials", "M&MFIN": "Financials", "BAJAJHLDNG": "Financials",
    "HDFCAMC": "Financials", "SBICARD": "Financials", "MFSL": "Financials",
    "IRFC": "Financials", "JIOFIN": "Financials", "LICI": "Financials",
    "PAYTM": "Financials", "POLICYBZR": "Financials",
    # IT
    "TCS": "IT", "INFY": "IT", "WIPRO": "IT", "HCLTECH": "IT", "TECHM": "IT",
    "LTM": "IT",  # LTIMindtree (Yahoo symbol LTM)
    "PERSISTENT": "IT", "COFORGE": "IT", "MPHASIS": "IT",
    "OFSS": "IT", "TATAELXSI": "IT", "NAUKRI": "IT", "TATACOMM": "Telecom",
    # Energy, oil & gas, power
    "RELIANCE": "Energy", "ONGC": "Energy", "BPCL": "Energy", "IOC": "Energy",
    "HINDPETRO": "Energy", "GAIL": "Energy", "PETRONET": "Energy", "IGL": "Energy",
    "COALINDIA": "Energy", "NTPC": "Energy", "POWERGRID": "Energy", "NHPC": "Energy",
    "TATAPOWER": "Energy", "ADANIPOWER": "Energy", "ADANIGREEN": "Energy",
    "ADANIENSOL": "Energy", "TORNTPOWER": "Energy", "JSWENERGY": "Energy",
    "CESC": "Energy", "SUZLON": "Energy", "ADANIENT": "Energy",
    # Autos & auto parts
    "MARUTI": "Auto", "M&M": "Auto", "BAJAJ-AUTO": "Auto", "HEROMOTOCO": "Auto",
    "EICHERMOT": "Auto", "TVSMOTOR": "Auto", "ASHOKLEY": "Auto", "BOSCHLTD": "Auto",
    "TMPV": "Auto",  # Tata Motors (renamed TMPV after the 2025 demerger)
    "MOTHERSON": "Auto", "BHARATFORG": "Auto", "APOLLOTYRE": "Auto", "MRF": "Auto",
    "EXIDEIND": "Auto", "BALKRISIND": "Auto", "ESCORTS": "Auto", "TIINDIA": "Auto",
    # FMCG / consumer staples
    "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
    "DABUR": "FMCG", "MARICO": "FMCG", "GODREJCP": "FMCG", "COLPAL": "FMCG",
    "TATACONSUM": "FMCG", "UNITDSPR": "FMCG", "UBL": "FMCG", "VBL": "FMCG",
    # Pharma & healthcare
    "SUNPHARMA": "Pharma", "DRREDDY": "Pharma", "CIPLA": "Pharma", "DIVISLAB": "Pharma",
    "LUPIN": "Pharma", "AUROPHARMA": "Pharma", "TORNTPHARM": "Pharma",
    "APOLLOHOSP": "Pharma", "BIOCON": "Pharma", "GLENMARK": "Pharma",
    "ZYDUSLIFE": "Pharma", "ALKEM": "Pharma", "IPCALAB": "Pharma",
    "LAURUSLABS": "Pharma", "MANKIND": "Pharma",
    # Metals, mining, chemicals
    "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals", "VEDL": "Metals",
    "SAIL": "Metals", "NMDC": "Metals", "JINDALSTEL": "Metals", "HINDZINC": "Metals",
    "NATIONALUM": "Metals", "UPL": "Metals", "TATACHEM": "Metals", "SRF": "Metals",
    "PIIND": "Metals", "AARTIIND": "Metals", "DEEPAKNTR": "Metals",
    # Cement, construction, real estate, capital goods, infra
    "ULTRACEMCO": "Industrials", "GRASIM": "Industrials", "SHREECEM": "Industrials",
    "AMBUJACEM": "Industrials", "ACC": "Industrials", "LT": "Industrials",
    "DLF": "Industrials", "GODREJPROP": "Industrials", "OBEROIRLTY": "Industrials",
    "PRESTIGE": "Industrials", "LODHA": "Industrials", "UNITECH": "Industrials",
    "BEL": "Industrials", "HAL": "Industrials", "BHEL": "Industrials",
    "SIEMENS": "Industrials", "ABB": "Industrials", "CUMMINSIND": "Industrials",
    "ADANIPORTS": "Industrials", "CONCOR": "Industrials", "GMRAIRPORT": "Industrials",
    "RVNL": "Industrials", "MAZDOCK": "Industrials", "POLYCAB": "Industrials",
    # Consumer discretionary
    "TITAN": "Consumer", "ASIANPAINT": "Consumer", "PIDILITIND": "Consumer",
    "BERGEPAINT": "Consumer", "HAVELLS": "Consumer", "VOLTAS": "Consumer",
    "PAGEIND": "Consumer", "TRENT": "Consumer", "DMART": "Consumer",
    "INDIGO": "Consumer", "IRCTC": "Consumer", "JUBLFOOD": "Consumer",
    "INDHOTEL": "Consumer", "DIXON": "Consumer", "ETERNAL": "Consumer",
    "NYKAA": "Consumer", "ZEEL": "Consumer", "SUNTV": "Consumer",
    # Telecom
    "BHARTIARTL": "Telecom", "IDEA": "Telecom", "INDUSTOWER": "Telecom",
    "RCOM": "Telecom",
}

# Former large caps that Yahoo no longer has (delisted after a merger or
# bankruptcy). We cannot download them, so the backtest misses them. Listed
# here so the limitation is explicit, and so you can name it in an interview.
DELISTED_NOT_AVAILABLE = {
    "HDFC": "merged into HDFCBANK, Jul 2023",
    "RANBAXY": "merged into SUNPHARMA, 2015",
    "CAIRN": "merged into VEDL, 2017",
    "IDFC": "merged into IDFCFIRSTB, 2024",
    "DHFL": "bankrupt, delisted 2021",
    "JPASSOCIAT": "insolvency, no Yahoo history",
    "INFRATEL": "merged into INDUSTOWER, 2020",
    "MINDTREE": "merged into LTIMindtree (LTM), 2022",
}

# Known one-day price jumps in Yahoo's data that are NOT real returns.
# Yahoo adjusts prices for splits and dividends, but often NOT for demergers
# (a company spins off a division, the parent's price drops, but shareholders
# receive the new company's shares, so nobody lost money). Left in, these
# show up as fake -40% to -65% "returns" and poison both features and labels.
# step1 rescales the history BEFORE each date so the jump disappears.
# Found by listing every one-day move above 30% and checking the news.
PRICE_FIXES = {
    ("ADANIENT", "2015-06-03"): "demerger of Adani Ports/Power/Transmission",
    ("TMPV", "2025-10-14"): "Tata Motors demerger of the commercial vehicle business",
    ("VEDL", "2026-04-30"): "Vedanta demerger into 5 companies (ex-date)",
    ("TRENT", "2026-01-01"): "Yahoo data error: -33% on a normal-volume holiday, no news",
}

# ----------------------------------------------------------------------------
# Universe, part 2: point-in-time selection (step1b)
# ----------------------------------------------------------------------------
UNIVERSE_SIZE = 100          # trade the 100 most-liquid candidates each month
UNIVERSE_LOOKBACK = 63       # liquidity = median daily turnover over ~3 months
UNIVERSE_FILE = DATA_DIR / "universe.parquet"   # written by step 1b

MARKET_TICKER = "^NSEI"      # NIFTY 50 index (our "market")
VIX_TICKER = "^INDIAVIX"     # India VIX (market fear gauge, used for regimes later)

# ----------------------------------------------------------------------------
# Research settings
# ----------------------------------------------------------------------------
HORIZON = 5                  # we predict the next 5 trading days (about 1 week)
BETA_WINDOW = 60             # short-window beta, used as a model feature

# Beta used for HEDGING and for the market-neutral label. A 60-day beta is
# noisy: measured on 2011-2023, a stock's next-60-day beta moves only 0.55
# for every 1.0 of its estimated 60-day beta (the rest is estimation noise),
# so hedging with it over-hedges. A 252-day beta is steadier (slope 0.80),
# and shrinking it toward the market average of 1.0 removes the rest of the
# bias:   beta_hedge = BETA_SHRINK x beta_252d + (1 - BETA_SHRINK) x 1.0
# This is the same idea as the well-known Blume adjustment (0.67 / 0.33);
# 0.80 is the slope we measured on our own development data.
HEDGE_BETA_WINDOW = 252
BETA_SHRINK = 0.80

# Price floor on the price actually seen on the exchange (not split-adjusted).
# NSE's tick size is ₹0.05, so a one-tick spread is 25 bps at ₹20 but 0.3 bps
# at ₹1,500. Very cheap stocks are also where retail-driven spikes and
# circuit limits live (IDEA, YESBANK, SUZLON, RCOM, UNITECH at their lows).
PRICE_FLOOR = 20
MIN_HISTORY_DAYS = 252       # a stock needs 1 year of history before we use it
MIN_MEDIAN_TURNOVER = 10e7   # ₹10 crore median daily traded value (1 crore = 1e7)

# ----------------------------------------------------------------------------
# Validation: walk-forward folds, purge, embargo, and the locked "vault"
# ----------------------------------------------------------------------------
# THE VAULT. Everything from VAULT_START onward is the final test period.
# No script in Parts 1 and 2 may look at returns in it: no tuning, no peeking
# at IC, no "let me just check". It is opened ONCE, in Part 3, after every
# choice (features, models, regimes, costs, optimizer settings) is frozen.
# Every decision made while looking at a period quietly fits to that period;
# the vault is the only period that stays honest.
VAULT_START = "2024-01-01"

# Development folds: one test year at a time, 2016 ... 2023.
TRAIN_YEARS = 5              # train on the previous 5 years (rolling window)
FIRST_TEST_YEAR = 2016       # first out-of-sample year
LAST_DEV_YEAR = 2023         # last fold before the vault

# Purge: the label on day t uses prices up to t+HORIZON, so the last HORIZON
# training days have labels that overlap the test period. We drop them.
# Embargo: an EXTRA gap after the purge. Features like 5-day and 20-day
# returns overlap from one day to the next, so days right before the test
# period look very similar to the first test days. A few days of gap keeps
# that similarity from flattering the test score.
EMBARGO_DAYS = 5

# ----------------------------------------------------------------------------
# Rough trading cost for Part 1 (the full Indian cost model comes in Part 3)
# ----------------------------------------------------------------------------
# Cost charged per rupee traded, one way, in basis points (1 bp = 0.01%).
# 15 bps is a rough all-in guess for liquid NSE large caps: STT, exchange
# fees, stamp duty, brokerage, plus a little slippage. We also show results
# at other cost levels so you can see how sensitive the strategy is.
ROUGH_COST_BPS = 15
COST_GRID_BPS = [0, 5, 10, 15, 20, 30]
