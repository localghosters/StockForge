from pathlib import Path

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "database" / "stockforge.db"

TICKERS = ["AAPL", "MSFT", "RELIANCE.NS", "GOOGL", "JPM", "XOM", "INFY.NS", "HDFCBANK.NS"]
START_DATE = "2018-01-01"
END_DATE = None

SHORT_WINDOW = 20
LONG_WINDOW = 50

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