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
START_DATE = "2012-01-01"   # we need ~1 year of "warm-up" history for 252-day features
END_DATE = None             # None = up to today

# ----------------------------------------------------------------------------
# Universe: which stocks we trade
# ----------------------------------------------------------------------------
# Yahoo Finance uses the NSE symbol + ".NS" (e.g. RELIANCE -> RELIANCE.NS).
#
# WARNING: SURVIVORSHIP BIAS
# This is a list of stocks that are big *today*. In 2015 you could not have
# known that TRENT or BEL would become large caps. Testing only on today's
# winners makes the backtest look better than reality. We deliberately include
# a few fallen names (YESBANK, IDEA) as a reminder, and in a later step we will
# replace this list with historical NIFTY index membership ("point-in-time").
#
# The sector tag is used later for sector-neutral portfolios.
UNIVERSE = {
    # Banks & financials
    "HDFCBANK": "Financials", "ICICIBANK": "Financials", "KOTAKBANK": "Financials",
    "AXISBANK": "Financials", "SBIN": "Financials", "INDUSINDBK": "Financials",
    "BANKBARODA": "Financials", "PNB": "Financials", "CANBK": "Financials",
    "YESBANK": "Financials", "BAJFINANCE": "Financials", "BAJAJFINSV": "Financials",
    "CHOLAFIN": "Financials", "SHRIRAMFIN": "Financials", "MUTHOOTFIN": "Financials",
    "HDFCLIFE": "Financials", "SBILIFE": "Financials", "ICICIPRULI": "Financials",
    "ICICIGI": "Financials", "PFC": "Financials", "RECLTD": "Financials",
    # IT
    "TCS": "IT", "INFY": "IT", "WIPRO": "IT", "HCLTECH": "IT", "TECHM": "IT",
    "LTIM": "IT", "PERSISTENT": "IT", "COFORGE": "IT", "MPHASIS": "IT",
    # Energy, oil & gas, power
    "RELIANCE": "Energy", "ONGC": "Energy", "BPCL": "Energy", "IOC": "Energy",
    "GAIL": "Energy", "COALINDIA": "Energy", "NTPC": "Energy", "POWERGRID": "Energy",
    "TATAPOWER": "Energy", "ADANIENT": "Energy", "ADANIPORTS": "Industrials",
    # Autos
    "MARUTI": "Auto", "M&M": "Auto", "BAJAJ-AUTO": "Auto", "HEROMOTOCO": "Auto",
    "EICHERMOT": "Auto", "TVSMOTOR": "Auto", "ASHOKLEY": "Auto", "BOSCHLTD": "Auto",
    # FMCG / consumer staples
    "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
    "DABUR": "FMCG", "MARICO": "FMCG", "GODREJCP": "FMCG", "COLPAL": "FMCG",
    "TATACONSUM": "FMCG",
    # Pharma & healthcare
    "SUNPHARMA": "Pharma", "DRREDDY": "Pharma", "CIPLA": "Pharma", "DIVISLAB": "Pharma",
    "LUPIN": "Pharma", "AUROPHARMA": "Pharma", "TORNTPHARM": "Pharma",
    "APOLLOHOSP": "Pharma",
    # Metals & mining
    "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals", "VEDL": "Metals",
    "SAIL": "Metals", "NMDC": "Metals", "JINDALSTEL": "Metals",
    # Cement, construction, real estate, capital goods
    "ULTRACEMCO": "Industrials", "GRASIM": "Industrials", "SHREECEM": "Industrials",
    "AMBUJACEM": "Industrials", "ACC": "Industrials", "LT": "Industrials",
    "DLF": "Industrials", "GODREJPROP": "Industrials", "BEL": "Industrials",
    "HAL": "Industrials",
    # Consumer discretionary
    "TITAN": "Consumer", "ASIANPAINT": "Consumer", "PIDILITIND": "Consumer",
    "BERGEPAINT": "Consumer", "HAVELLS": "Consumer", "VOLTAS": "Consumer",
    "PAGEIND": "Consumer", "TRENT": "Consumer", "DMART": "Consumer",
    "INDIGO": "Consumer", "IRCTC": "Consumer",
    # Telecom
    "BHARTIARTL": "Telecom", "IDEA": "Telecom",
}

MARKET_TICKER = "^NSEI"      # NIFTY 50 index (our "market")
VIX_TICKER = "^INDIAVIX"     # India VIX (market fear gauge, used for regimes later)

# ----------------------------------------------------------------------------
# Research settings
# ----------------------------------------------------------------------------
HORIZON = 5                  # we predict the next 5 trading days (about 1 week)
BETA_WINDOW = 60             # days used to estimate each stock's beta to NIFTY
MIN_HISTORY_DAYS = 252       # a stock needs 1 year of history before we use it
MIN_MEDIAN_TURNOVER = 10e7   # ₹10 crore median daily traded value (1 crore = 1e7)

# Walk-forward validation (step 3)
TRAIN_YEARS = 4              # train on the previous 4 years
FIRST_TEST_YEAR = 2018       # first out-of-sample year
