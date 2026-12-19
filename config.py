import secretshield

from pathlib import Path

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "database" / "stockforge.db"

TICKERS = ["AAPL", "MSFT", "RELIANCE.NS", "GOOGL", "JPM", "XOM", "INFY.NS", "HDFCBANK.NS"]
START_DATE = "2018-01-01"
END_DATE = None

SHORT_WINDOW = 20
LONG_WINDOW = 50

# Filtered SMA crossover (strategies/sma_crossover.py, registry name
# "sma_crossover_filtered"): entries also need ADX at or above this and the
# two averages separated by at least this many ATRs. Conventional round
# numbers fixed in advance, not fitted; the raw crossover is still
# available as "sma_crossover" for comparison.
SMA_ADX_MIN = 20.0
SMA_MIN_GAP_ATR = 0.5

INITIAL_CAPITAL = 100000
FEE_RATE = 0.001

EVAL_START = "2023-01-01"

ADX_TREND = 25
ADX_RANGE = 20
VOL_CAP = 0.80

SAVE_FILES = False

ALLOW_SHORT = True
SHORT_BORROW_RATE = 0.02

# Annual yield earned on the uninvested part of the portfolio (cash).
# 0.0 keeps the original behaviour. Set a short-term rate appropriate for your currency.
CASH_RATE = 0.0

SHOW_CHARTS = True
DETAIL_TICKERS = ["AAPL"]

# --- live portfolio (python stockforge.py signals / track, and the dashboard's live tabs) ---
# The trend-filter basket the research supports: diversified asset classes, long-only.
# Change these to instruments you can actually trade; re-run research.robustness on them first.
LIVE_TICKERS = ["SPY", "QQQ", "EFA", "TLT", "GLD"]
LIVE_VOL_TARGET = 0.10      # annual volatility target for each asset; 0 or None turns it off
LIVE_FEE_RATE = 0.001       # cost per unit traded, used by the paper tracker
LIVE_BAND = 0.05           # rebalance band for the live signals (0 = off). research.band_study on real data: 0.05 cut trade
                           # days per ticker from about 175-185 a year to about 40 with no measurable cost; wider bands
                           # trade less but react later and the evidence for them is mixed
LIVE_LOOKBACKS = (50, 100, 200)   # moving-average lookbacks of the trend vote. Walk-forward (research.walk_forward --rule vote)
                           # preferred the slower (100, 150, 200), directionally but not conclusively; the default is
                           # unchanged on purpose, because switching to a sweep's winner is hindsight retuning
