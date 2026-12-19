import secretshield

US_LARGE = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "AVGO", "JPM", "LLY",
    "V", "UNH", "XOM", "MA", "COST", "HD", "PG", "JNJ", "ABBV", "NFLX",
    "BAC", "WMT", "CRM", "ORCL", "CVX", "KO", "MRK", "AMD", "PEP", "TMO",
    "ADBE", "ACN", "LIN", "MCD", "CSCO", "ABT", "WFC", "DHR", "TXN", "PM",
    "QCOM", "DIS", "VZ", "INTU", "IBM", "CAT", "GE", "AMGN", "UNP", "AMAT",
    "GS", "LOW", "HON", "NEE", "RTX", "PFE", "BKNG", "T", "ISRG", "MS",
    "BLK", "COP", "AXP", "SYK", "TJX", "LMT", "VRTX", "MDT", "C", "BA",
    "ADP", "DE", "GILD", "UPS", "MU", "MDLZ", "CB", "SO", "MO", "DUK",
    "CL", "MMM", "BMY", "SBUX", "INTC", "CVS", "TGT", "USB", "PNC", "COF",
]

# NOTE: US_LARGE is a list of today's large companies, picked with hindsight. Strategies and buy and hold
# both look better on it than they would have in real time (survivorship bias).
US_SMALL = US_LARGE[:25]

# Diversified asset classes: the universe the project's trend-filter evidence is about.
ETF_ASSETS = ["SPY", "QQQ", "EFA", "TLT", "GLD"]

UNIVERSES = {
    "us_small": US_SMALL,
    "us_large": US_LARGE,
    "etf_assets": ETF_ASSETS,
}