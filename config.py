import secretshield

from pathlib import Path

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "database" / "stockforge.db"

TICKERS = ["SPY", "QQQ", "EFA", "TLT", "GLD", "IEF", "EEM", "VNQ", "DBC"]
START_DATE = "2004-01-01"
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

EVAL_START = "2012-01-01"

# Descriptive market-regime labels only; they do not gate strategy signals.
ADX_TREND = 25
ADX_RANGE = 20
VOL_CAP = 0.80

SAVE_FILES = False

# Long/cash by default. On 2012-2016 SPY, QQQ and EEM sample data the long/short breakout
# lost money while long/cash did not (see the upgrade report). Run main.py with the short
# option to reproduce the old behaviour. This is loss reduction, not evidence of an edge.
ALLOW_SHORT = False
SHORT_BORROW_RATE = 0.02

# Annual yield earned on the uninvested part of the portfolio (cash).
# 0.0 keeps the original behaviour. Set a short-term rate appropriate for your currency.
CASH_RATE = 0.0

SHOW_CHARTS = True

# --- live portfolio (python stockforge.py signals / track, and the dashboard's live tabs) ---
# Example diversified, long-only basket; prior in-sample results do not establish an edge.
# Change these to instruments you can actually trade; re-run research.robustness on them first.
LIVE_TICKERS = ["SPY", "QQQ", "EFA", "TLT", "GLD", "IEF", "EEM", "VNQ", "DBC"]
LIVE_VOL_TARGET = 0.0       # disabled: the strategy's position size is its trend vote
LIVE_FEE_RATE = 0.001       # cost per unit traded, used by the paper tracker
LIVE_DRAWDOWN_REDUCTION = -0.075
LIVE_DRAWDOWN_REACTIVATION = -0.0375
LIVE_DRAWDOWN_REDUCED_EXPOSURE = 0.5
LIVE_BAND = 0.05           # retains the live interface; has no effect on 1/3-step unscaled votes
LIVE_LOOKBACKS = (50, 100, 200)  # restored baseline; do not select parameters for chart returns
