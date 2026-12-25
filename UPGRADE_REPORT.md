# Upgrade report

This is a **partial** delivery of the requested major upgrade.

## Done
- `data/timeframes.py`: 15m/1h/4h session-aware candles (DST, early closes, partial/missing candles).
- `data/alpaca.py`: optional read-only stock bar provider, using the existing provider interface.
- `visualisation/alpaca_section.py`: Alpaca candle viewer at the top of the Advanced "Market data"
  tab, with a ? guide on every new control.
- `tests/test_alpaca.py`, `.env.example`. `tests/test_help_text.py` now also scans the new section.

## Not done
- Intraday timeframes are **not** available in backtests, strategies, benchmarks, CLI or other
  pickers. Existing metrics assume daily bars (252 per year).
- No FOSS integration; research incomplete.
- No strategy-performance fix, holdout study or exposure-matched comparison. The Figure 10 losses
  were **not reproduced**.
- No other dashboard upgrades; no browser smoke test; no lint run.
- PR #130/#133 status not checked (the archive has no Git metadata).

## Strategy lead to check next (hypothesis, not a finding)
`main.py` runs `trend_breakout` (20/10) with `ALLOW_SHORT=True`. Shorting assets that mostly rose
could contribute to the reported losses. Compare long-only, long/short and exposure-matched Buy &
Hold on a development period, keeping a later holdout untouched. No default was changed.

## Test results
- Focused (test_alpaca, test_help_text, test_dashboard, test_cli): 28 passed.
- Broad run without the four slowest files: stopped by a 140 s limit; 477 passes and 0 failures/errors shown before the stop. Not a complete run.
- After the change, test_overview, test_trend_investigation, test_trend_diagnostics and test_band were not run,
  and the full suite was never completed. test_overview renders dashboard.py, so run it first.
- Before any change: files up to test_trend_investigation were run one by one and passed, except
  test_overview (10 passed, 1 timed out at 120 s on this single-CPU machine).
- compileall on data, visualisation and dashboard.py: passed.

Run `python -m pytest` before merging.
