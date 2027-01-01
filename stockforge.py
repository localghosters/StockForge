"""StockForge: one command for everything.

    python stockforge.py signals            # today's target weights (run after the market closes)
    python stockforge.py track              # how your paper portfolio is doing vs buy & hold
    python stockforge.py dashboard          # the web app
    python stockforge.py doctor             # check your installation
    python stockforge.py help               # all commands

Everything after the command is passed through, e.g.
    python stockforge.py signals SPY QQQ GLD --vol-target 0.10
    python stockforge.py robustness --cash-rate 0.03

Not financial advice. Backtests are hypothetical and do not guarantee future results.
"""

import secretshield

import importlib.metadata as metadata
import runpy
import subprocess
import sys
from pathlib import Path

__version__ = "3.0.0"
ROOT = Path(__file__).resolve().parent

# command -> (module run as __main__, description)
MODULES = {
    "signals": ("live.signals_today", "today's target weights for your live basket; logs them to results/signals_log.csv"),
    "track": ("live.track", "paper-trading tracker: your logged signals vs equal-weight buy & hold"),
    "rebalance": ("live.rebalance", "turn the latest targets into amounts and share counts for your capital and holdings"),
    "backtest": ("main", "the original command-line backtest on the tickers in config.py"),
    "robustness": ("research.robustness", "20-year multi-asset study with honest fills, costs and luck tests"),
    "lookback": ("research.lookback_sensitivity", "is the moving-average window a lucky choice?"),
    "walkforward": ("research.walk_forward", "re-choose the window each year from past data only, score it on the next year"),
    "select": ("research.strategy_selection", "choose a strategy per ticker using walk-forward risk and drawdown checks"),
    "bandstudy": ("research.band_study", "does a rebalance band help the live rule (fewer trades, same results)?"),
    "scorecard": ("research.scorecard", "grade a strategy on the default nine-ETF basket plus optional tickers"),
    "tune-strategies": ("research.strategy_tuning", "select and test Donchian/RSI parameters chronologically"),
    "portfolio": ("research.portfolio", "construct and backtest multi-asset portfolios with costs and benchmarks"),
    "predict": ("research.predictive_cli", "chronological predictive-model training and walk-forward evaluation"),
    "risk": ("research.risk", "profit-activated stop and advanced risk research"),
    "validate": ("research.validation_cli", "chronological strategy validation and reproducible JSON/Markdown reports"),
    "paper": ("papertrading.cli", "persistent simulated paper accounts and orders"),
    "optimise": ("optimisation.cli", "create, run, compare and export strategy optimisation experiments"),
    "forecast": ("research.forecasting_cli", "generate and comprehensively evaluate transparent multi-horizon forecasts"),
    "intelligence": ("research.intelligence_cli", "regimes, volatility, correlations, stress, monitoring and reports"),
    "research-data": ("research.infrastructure_cli", "point-in-time universe, benchmark, report-schema and historical-validation tools"),
}
HELP = f"""StockForge {__version__}: research-backed trend-following signals, a paper tracker and a dashboard.

usage: python stockforge.py <command> [options]

daily use
  signals      {MODULES['signals'][1]}
  track        {MODULES['track'][1]}
  rebalance    {MODULES['rebalance'][1]}
  dashboard    the web app (backtest overview, paper tracking, scorecard, advanced dashboard with monitoring)

research
  backtest     {MODULES['backtest'][1]}
  robustness   {MODULES['robustness'][1]}
  lookback     {MODULES['lookback'][1]}
  scorecard    {MODULES['scorecard'][1]}
  tune-strategies {MODULES['tune-strategies'][1]}
  walkforward  {MODULES['walkforward'][1]}
  select       {MODULES['select'][1]}
  bandstudy    {MODULES['bandstudy'][1]}
  portfolio    {MODULES['portfolio'][1]}
  predict      {MODULES['predict'][1]}
  risk         {MODULES['risk'][1]}
  validate     {MODULES['validate'][1]}
  paper        {MODULES['paper'][1]}
  optimise     {MODULES['optimise'][1]}  (subcommands: create, run, status, show, list, compare, export, reproduce)
  forecast     {MODULES['forecast'][1]}  (subcommands: generate, compare, study, history, evaluate)
  intelligence {MODULES['intelligence'][1]}  (subcommands: regimes, volatility, correlation, summary, stress, scenario, risk, rebalance, monitor, report)
  research-data {MODULES['research-data'][1]}  (subcommands: universe, benchmark, report, historical)

setup
  doctor       check Python, packages, folders and (with --online) data access
  version      print the version

Add --help after a command for its options, e.g. `python stockforge.py signals --help`.
Not financial advice.
"""

REQUIRED = ["pandas", "numpy", "scipy", "yfinance", "matplotlib", "streamlit", "plotly",
            "secretshield"]
OPTIONAL = ["pytest"]


def doctor(argv):
    online = "--online" in argv
    problems = 0
    print(f"StockForge {__version__} | Python {sys.version.split()[0]} | {ROOT}")
    if sys.version_info < (3, 12):
        print("  --  untested Python version: StockForge is developed on 3.12 and also used on 3.14")
    for name, required in [(p, True) for p in REQUIRED] + [(p, False) for p in OPTIONAL]:
        try:
            print(f"  ok  {name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            tag = "!! missing" if required else "-- optional, not installed"
            print(f"  {tag}  {name}")
            problems += int(required)
    for folder in ("database", "results"):
        path = ROOT / folder
        try:
            path.mkdir(exist_ok=True)
            probe = path / ".write_test"
            probe.write_text("x")
            probe.unlink()
            print(f"  ok  {folder}/ is writable")
        except OSError as e:
            print(f"  !! cannot write to {folder}/: {e}")
            problems += 1

    sys.path.insert(0, str(ROOT))
    import config
    print(f"  ok  live basket {config.LIVE_TICKERS}, vol target {config.LIVE_VOL_TARGET}, cash rate {config.CASH_RATE}")
    log = ROOT / "results" / "signals_log.csv"
    if log.exists():
        from live.log import read_log
        df = read_log(log)
        if len(df):
            print(f"  ok  signal log: {df['last_date'].nunique()} signal dates, latest {df['last_date'].max().date()}")
        else:
            print("  --  signal log exists but is empty")
    else:
        print("  --  no signal log yet (created by `python stockforge.py signals`)")

    if online:
        try:
            from datetime import date, timedelta
            from data.fetch import download_prices
            df = download_prices("SPY", (date.today() - timedelta(days=30)).isoformat())
            if len(df):
                print(f"  ok  downloaded {len(df)} SPY bars, latest {df.index[-1].date()}")
            else:
                print("  !! the download returned no data (network, or Yahoo rate limit)")
                problems += 1
        except Exception as e:
            print(f"  !! download failed: {e}")
            problems += 1
    else:
        print("  --  data access not tested (add --online)")

    if problems:
        print(f"\n{problems} problem(s). Missing packages: pip install -r requirements.txt")
    else:
        print("\nAll good.")
    return 1 if problems else 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(HELP)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd in ("-V", "--version", "version"):
        print(f"StockForge {__version__}")
        return 0
    if cmd == "doctor":
        return doctor(rest)
    if cmd == "dashboard":
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard.py"), *rest])
    if cmd in MODULES:
        sys.path.insert(0, str(ROOT))
        module = MODULES[cmd][0]
        saved = sys.argv
        sys.argv = [module, *rest]
        sys.modules.pop(module, None)           # run it fresh, as `python -m` would
        try:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        except SystemExit as e:                  # argparse --help/errors and `raise SystemExit(main())`
            return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        finally:
            sys.argv = saved
        return 0
    print(f"unknown command: {cmd}\n")
    print(HELP)
    return 2


if __name__ == "__main__":
    sys.exit(main())
