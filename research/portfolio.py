"""CLI and data helpers for multi-asset portfolio research."""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import config
from data.fetch import download_prices
from database.db import create_tables, load_prices, save_prices
from backtesting.execution import ExecutionCostModel
from portfolio.backtest import backtest_portfolio
from portfolio.risk import (
    analyze_portfolio,
    drawdown_series,
    historical_tail_risk,
    parametric_tail_risk,
    rolling_risk_metrics,
)
from data.evaluation import evaluation_profile
from data.benchmarks import align_benchmark_returns
from portfolio.metric_formatting import format_metric, format_metric_frame
from data.markets import infer_market
from research.canonical_evaluation import evaluate_portfolio
from portfolio.risk_controls import (
    ConcentrationControl,
    DrawdownControl,
    HoldingPeriodControl,
    LossLimitControl,
    PositionLimits,
    VolatilityTargetControl,
)

METHODS = (
    "equal_weight",
    "inverse_volatility",
    "minimum_variance",
    "maximum_sharpe",
    "risk_parity",
    "momentum",
    "risk_budget",
)


def parse_mapping_assignments(
    assignments: str | Sequence[str] | None,
    *,
    name: str,
    value_parser: Callable[[str], object] | None = None,
) -> dict[str, object]:
    """Parse comma-separated or repeated ``KEY=VALUE`` configuration entries."""
    if assignments is None:
        return {}
    entries = assignments.split(",") if isinstance(assignments, str) else assignments
    result = {}
    for entry in entries:
        if not isinstance(entry, str) or "=" not in entry:
            raise ValueError(f"{name} entries must use KEY=VALUE syntax")
        key, value = (part.strip() for part in entry.split("=", 1))
        if not key or not value:
            raise ValueError(f"{name} entries must have non-empty keys and values")
        if key in result:
            raise ValueError(f"{name} contains duplicate key {key!r}")
        try:
            result[key] = value_parser(value) if value_parser else value
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} value for {key!r} is invalid: {value!r}") from exc
    return result


def prices_to_returns(prices):
    """Convert ticker -> adjusted-price frames into aligned close-to-close returns."""
    if not prices:
        raise ValueError("at least one price series is required")
    series = {}
    for ticker, frame in prices.items():
        if not isinstance(frame, pd.DataFrame) or "close" not in frame:
            raise ValueError(f"{ticker}: price frame must contain a close column")
        close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
        if not isinstance(close.index, pd.DatetimeIndex):
            raise ValueError(f"{ticker}: prices must use a DatetimeIndex")
        if close.index.hasnans or not close.index.is_monotonic_increasing or close.index.has_duplicates:
            raise ValueError(f"{ticker}: price dates must be unique and sorted")
        if close.isna().any() or not np.isfinite(close.to_numpy()).all() or not (close > 0).all():
            raise ValueError(f"{ticker}: close prices must be finite and positive")
        if close.index.to_series().diff().dropna().gt(pd.Timedelta(days=10)).any():
            raise ValueError(f"{ticker}: price history contains a gap longer than 10 calendar days")
        series[ticker] = close.rename(ticker)
    dates = pd.Index(sorted(set().union(*(set(values.index) for values in series.values()))))
    aligned_series = []
    for name, values in series.items():
        observed = values.reindex(dates)
        last_observation = pd.Series(dates, index=dates).where(observed.notna()).ffill()
        stale = pd.Index(dates) - pd.DatetimeIndex(last_observation)
        if stale.dropna().to_series().gt(pd.Timedelta(days=10)).any():
            raise ValueError(f"{name}: last available close would be stale for more than 10 calendar days")
        # A prior close is a stale mark on dates when that market is closed.
        aligned_series.append(observed.ffill().rename(name))
    aligned = pd.concat(aligned_series, axis=1)
    return aligned.pct_change(fill_method=None)


def _get_prices(ticker):
    frame = load_prices(ticker)
    if frame.empty:
        frame = download_prices(ticker, config.START_DATE, config.END_DATE)
        if frame.empty:
            raise ValueError(f"{ticker}: no adjusted price history was returned")
        save_prices(ticker, frame)
        frame = load_prices(ticker)
    return frame


def _instruction_weights(rebalances, index, assets):
    instructions = pd.DataFrame(np.nan, index=index, columns=assets, dtype=float)
    if rebalances is None or rebalances.empty:
        return instructions
    for date, row in rebalances.iterrows():
        if date in instructions.index:
            instructions.loc[date, assets] = row.reindex(assets).to_numpy(dtype=float)
    return instructions


def _legacy_metric_view(evaluation, periods_per_year, risk_free_rate):
    daily = evaluation["daily"]
    weights = evaluation["weights"]
    metrics = analyze_portfolio(
        daily["portfolio_return"],
        weights=weights,
        turnover=daily["turnover"],
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    metrics.update(evaluation["report"]["metrics"])
    return metrics


def evaluate_portfolio_prices(
    prices,
    *,
    method="equal_weight",
    lookback=126,
    min_observations=60,
    rebalance="monthly",
    fee_rate=0.001,
    cash_rate=0.0,
    min_weight=0.0,
    max_weight=1.0,
    start=None,
    cash_reserve=0.0,
    risk_controls=None,
    costs=None,
    benchmark_prices=None,
    liquidity=None,
    initial_capital=100000.0,
    asset_groups=None,
    group_limits=None,
    risk_budgets=None,
    benchmark_alignment="strict",
):
    """Use trailing allocation rules for decisions and the canonical next-open engine for P&L."""
    benchmark_alignment = str(benchmark_alignment).strip().lower()
    if benchmark_alignment not in {"strict", "intersection"}:
        raise ValueError("benchmark_alignment must be strict or intersection")
    assets = list(prices)
    if not assets:
        raise ValueError("at least one asset is required")
    market_keys = {infer_market(asset).market for asset in assets}
    if len(market_keys) > 1:
        raise ValueError("portfolio assets cross the India/US market boundary")
    market = next(iter(market_keys), "United States")
    profile = evaluation_profile(market)
    returns = prices_to_returns(prices)
    decision = backtest_portfolio(
        returns,
        method=method,
        lookback=lookback,
        min_observations=min_observations,
        rebalance=rebalance,
        fee_rate=fee_rate,
        cash_rate=cash_rate,
        min_weight=min_weight,
        max_weight=max_weight,
        cash_reserve=cash_reserve,
        start=start,
        risk_controls=risk_controls,
        asset_groups=asset_groups,
        group_limits=group_limits,
        risk_budgets=risk_budgets,
    )
    equal_decision = (
        decision if method == "equal_weight" and not risk_controls else backtest_portfolio(
            returns,
            method="equal_weight",
            lookback=lookback,
            min_observations=min_observations,
            rebalance=rebalance,
            fee_rate=fee_rate,
            cash_rate=cash_rate,
            min_weight=min_weight,
            max_weight=max_weight,
            cash_reserve=cash_reserve,
            start=start,
            asset_groups=asset_groups,
            group_limits=group_limits,
        )
    )
    index = decision["daily"].index
    instructions = _instruction_weights(decision["instructions"], index, assets)
    equal_instructions = _instruction_weights(equal_decision["rebalances"], index, assets)
    buy_hold_instructions = _instruction_weights(
        decision["buy_hold_rebalances"], index, assets
    )

    selected = evaluate_portfolio(
        prices,
        instructions,
        market=market,
        start=index[0],
        end=index[-1],
        fill="next_open",
        fee_rate=fee_rate,
        costs=costs,
        cash_rate=cash_rate,
        risk_free_rate=cash_rate,
        periods_per_year=profile.periods_per_year,
        liquidity=liquidity,
        initial_capital=initial_capital,
        benchmark_prices=benchmark_prices,
        benchmark_alignment=benchmark_alignment,
        strategy=method,
    )
    equal = evaluate_portfolio(
        prices,
        equal_instructions,
        market=market,
        start=index[0],
        end=index[-1],
        fill="next_open",
        fee_rate=fee_rate,
        costs=costs,
        cash_rate=cash_rate,
        risk_free_rate=cash_rate,
        periods_per_year=profile.periods_per_year,
        liquidity=liquidity,
        initial_capital=initial_capital,
        strategy="equal_weight",
    )
    buy_hold = evaluate_portfolio(
        prices,
        buy_hold_instructions,
        market=market,
        start=index[0],
        end=index[-1],
        fill="next_open",
        fee_rate=fee_rate,
        costs=costs,
        cash_rate=cash_rate,
        risk_free_rate=cash_rate,
        periods_per_year=profile.periods_per_year,
        liquidity=liquidity,
        initial_capital=initial_capital,
        strategy="buy_hold",
    )

    selected_daily = selected["daily"]
    daily = pd.DataFrame(index=selected_daily.index)
    daily["portfolio_return"] = selected_daily["portfolio_return"]
    daily["portfolio_gross_return"] = (
        selected_daily["portfolio_return"]
        + selected_daily["transaction_cost"] / selected_daily["equity"].shift(1).fillna(initial_capital)
    )
    daily["portfolio_transaction_cost"] = (
        selected_daily["transaction_cost"] / selected_daily["equity"].shift(1).fillna(initial_capital)
    )
    daily["portfolio_equity"] = selected_daily["equity"] / initial_capital
    daily["portfolio_drawdown"] = drawdown_series(selected_daily["portfolio_return"])
    daily["portfolio_turnover"] = selected_daily["turnover"]
    for name, result in (("equal_weight", equal), ("buy_hold", buy_hold)):
        base = result["daily"]
        daily[f"{name}_return"] = base["portfolio_return"]
        daily[f"{name}_transaction_cost"] = (
            base["transaction_cost"] / base["equity"].shift(1).fillna(initial_capital)
        )
        daily[f"{name}_equity"] = base["equity"] / initial_capital
        daily[f"{name}_drawdown"] = drawdown_series(base["portfolio_return"])

    metrics = {
        "portfolio": _legacy_metric_view(
            selected, profile.periods_per_year, cash_rate
        ),
        "equal_weight": _legacy_metric_view(
            equal, profile.periods_per_year, cash_rate
        ),
        "buy_hold": _legacy_metric_view(
            buy_hold, profile.periods_per_year, cash_rate
        ),
    }
    latest_history = returns.loc[returns.index <= index[-1]].tail(lookback)
    risk = analyze_portfolio(
        selected_daily["portfolio_return"],
        weights=selected["weights"],
        turnover=selected_daily["turnover"],
        asset_returns=latest_history,
        risk_free_rate=cash_rate,
        periods_per_year=profile.periods_per_year,
    )
    if isinstance(benchmark_prices, pd.DataFrame) and "close" in benchmark_prices:
        benchmark_return_series = (
            pd.to_numeric(benchmark_prices["close"], errors="coerce")
            .astype(float)
            .pct_change(fill_method=None)
            .dropna()
        )
        portfolio_return_series = selected_daily["portfolio_return"].iloc[1:].dropna()
        aligned_returns = align_benchmark_returns(
            portfolio_return_series,
            benchmark_return_series,
            mode=benchmark_alignment,
        )
        benchmark_risk = analyze_portfolio(
            aligned_returns.portfolio_returns,
            risk_free_rate=cash_rate,
            periods_per_year=profile.periods_per_year,
            benchmark_returns=aligned_returns.benchmark_returns,
        )
        for key in (
            "benchmark_observations",
            "benchmark_beta",
            "annualized_tracking_error",
            "information_ratio",
            "annualized_alpha",
            "benchmark_total_return",
        ):
            risk[key] = benchmark_risk[key]
        risk["benchmark_alignment"] = dict(aligned_returns.report)
    portfolio_returns = selected_daily["portfolio_return"]
    risk["historical_tail_risk"] = historical_tail_risk(portfolio_returns, 0.95)
    risk["parametric_tail_risk"] = (
        parametric_tail_risk(portfolio_returns, 0.95)
        if len(portfolio_returns.dropna()) >= 2
        else {
            "method": "normal_parametric",
            "available": False,
            "reason": "at least two scored observations are required",
        }
    )
    rolling_risk = rolling_risk_metrics(
        portfolio_returns,
        window=63,
        periods_per_year=profile.periods_per_year,
    )
    rebalances = selected_daily.loc[
        selected_daily["turnover"] > 1e-12
    ].join(selected["weights"])
    buy_hold_rebalances = buy_hold["daily"].loc[
        buy_hold["daily"]["turnover"] > 1e-12
    ].join(buy_hold["weights"])
    report = selected["report"]
    warnings = list(decision["warnings"]) + list(report["warnings"])
    if benchmark_prices is None:
        warnings.append(
            f"No {profile.benchmark} benchmark prices were supplied; benchmark-relative performance is undefined."
        )
    return {
        "method": method,
        "daily": daily,
        "weights": selected["weights"],
        "rebalances": rebalances,
        "metrics": metrics,
        "risk": risk,
        "rolling_risk": rolling_risk,
        "correlation": latest_history.corr(),
        "risk_contributions": risk["risk_contributions"],
        "warnings": list(dict.fromkeys(warnings)),
        "assumptions": {
            **decision["assumptions"],
            "fill": "next_open",
            "return_timing": "weights are decided from prior-close information and executed at the next open",
            "transaction_cost_classification": "simulated_estimate",
            "market": profile.market,
            "currency": profile.currency,
            "benchmark": profile.benchmark,
            "benchmark_alignment": benchmark_alignment,
            "cost_source": report["assumptions"]["cost_schedule_source"],
        },
        "buy_hold_rebalances": buy_hold_rebalances,
        "risk_events": decision["risk_events"],
        "risk_controls": decision["risk_controls"],
        "canonical_report": report,
        "return_start": selected_daily.index[0],
        "return_end": selected_daily.index[-1],
        "assets": assets,
    }


def run_portfolio_research(
    tickers,
    method="equal_weight",
    lookback=126,
    min_observations=60,
    rebalance="monthly",
    fee_rate=None,
    cash_rate=None,
    min_weight=0.0,
    max_weight=1.0,
    start=None,
    price_loader=None,
    cash_reserve=0.0,
    risk_controls=None,
    benchmark_loader=None,
    costs=None,
    liquidity=None,
    initial_capital=100000.0,
    asset_groups=None,
    group_limits=None,
    risk_budgets=None,
    benchmark_alignment="strict",
):
    """Download/cache prices and run the canonical next-open portfolio engine."""
    tickers = list(dict.fromkeys(str(ticker).strip().upper() for ticker in tickers if str(ticker).strip()))
    if not tickers:
        raise ValueError("select at least one asset")
    loader = price_loader or _get_prices
    prices = {ticker: loader(ticker) for ticker in tickers}
    inferred_markets = {infer_market(ticker).market for ticker in tickers}
    if len(inferred_markets) > 1:
        raise ValueError("portfolio assets cross the India/US market boundary")
    market = next(iter(inferred_markets), "United States")
    benchmark_prices = None
    benchmark_warning = None
    benchmark_loader = benchmark_loader or loader
    profile = evaluation_profile(market)
    try:
        candidate = benchmark_loader(profile.benchmark)
        if isinstance(candidate, pd.DataFrame) and not candidate.empty:
            benchmark_prices = candidate
        else:
            benchmark_warning = f"{profile.benchmark}: benchmark data is unavailable"
    except (ValueError, KeyError, OSError) as exc:
        benchmark_warning = f"{profile.benchmark}: benchmark data is unavailable ({exc})"
    result = evaluate_portfolio_prices(
        prices,
        method=method,
        lookback=lookback,
        min_observations=min_observations,
        rebalance=rebalance,
        fee_rate=config.LIVE_FEE_RATE if fee_rate is None else fee_rate,
        cash_rate=config.CASH_RATE if cash_rate is None else cash_rate,
        min_weight=min_weight,
        max_weight=max_weight,
        start=start or config.EVAL_START,
        cash_reserve=cash_reserve,
        risk_controls=risk_controls,
        costs=costs,
        benchmark_prices=benchmark_prices,
        liquidity=liquidity,
        initial_capital=initial_capital,
        asset_groups=asset_groups,
        group_limits=group_limits,
        risk_budgets=risk_budgets,
        benchmark_alignment=benchmark_alignment,
    )
    if benchmark_warning:
        result["warnings"].append(benchmark_warning)
    return result


def _print_result(result):
    print(f"\nPortfolio method: {result['method']}")
    print(f"Assets: {', '.join(result['assets'])}")
    print(f"Scored period: {result['return_start'].date()} to {result['return_end'].date()}")
    settings = result["assumptions"]
    print(
        f"Estimation: {settings['lookback']} observations (minimum {settings['min_observations']}), "
        f"{settings['rebalance']} rebalance, fee {settings['fee_rate']:.3%}, "
        f"cash reserve {settings['cash_reserve']:.2%}, cash yield {settings['cash_rate']:.2%}"
    )
    print("Historical results are not forecasts or investment recommendations.")
    for warning in result["warnings"]:
        print(f"Warning: {warning}")

    comparison = pd.DataFrame(result["metrics"]).T[
        ["total_return", "annual_return", "annualized_volatility", "sharpe",
         "sortino", "calmar", "max_drawdown", "current_drawdown",
         "average_invested_exposure", "average_cash_exposure", "turnover_per_year",
         "concentration_hhi", "effective_number_of_assets", "largest_weight"]
    ]
    print("\nPerformance comparison")
    print(format_metric_frame(
        comparison,
        {
            "total_return": "total_return",
            "annual_return": "annual_return",
            "annualized_volatility": "annualized_volatility",
            "sharpe": "sharpe",
            "sortino": "sortino",
            "calmar": "calmar",
            "max_drawdown": "max_drawdown",
            "current_drawdown": "current_drawdown",
            "average_invested_exposure": "average_invested_exposure",
            "average_cash_exposure": "average_cash_exposure",
            "turnover_per_year": "turnover_per_year",
            "largest_weight": "average_exposure",
        },
    ).to_string())

    latest = result["weights"].iloc[-1].sort_values(ascending=False)
    print("\nLatest simulated weights (cash is uninvested)")
    print(latest[latest.abs() > 1e-8].map(lambda value: f"{value:.2%}").to_string())
    print(f"\nRebalances: {len(result['rebalances'])}")
    print(f"Latest turnover: {format_metric('turnover', result['rebalances']['turnover'].iloc[-1])}")
    print("\nHistorical risk contributions (latest weights and trailing sample covariance)")
    print(result["risk_contributions"].round(4).to_string())
    for estimator in ("historical_tail_risk", "parametric_tail_risk"):
        estimate = result["risk"][estimator]
        if estimate.get("available", True):
            print(
                f"{estimate['method']} 95% one-observation loss risk: "
                f"VaR {estimate['var']:.2%}, expected shortfall {estimate['cvar']:.2%}"
            )
        else:
            print(f"{estimate['method']} risk unavailable: {estimate['reason']}")
    for metric in (
        "benchmark_beta",
        "annualized_tracking_error",
        "information_ratio",
        "annualized_alpha",
    ):
        if metric in result["risk"]:
            value = result["risk"][metric]
            print(f"{metric.replace('_', ' ').title()}: {value if value is not None else 'unavailable'}")
    if not result["risk_events"].empty:
        print(f"\nRisk-control events: {len(result['risk_events'])}")
        print(result["risk_events"].tail(20).to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Construct and backtest a long-only asset portfolio")
    parser.add_argument("tickers", nargs="*", default=None,
                        help="Yahoo Finance symbols (default: config.LIVE_TICKERS)")
    parser.add_argument("--method", choices=METHODS, default="equal_weight")
    parser.add_argument("--lookback", type=int, default=126,
                        help="trailing complete daily observations used for allocations")
    parser.add_argument("--min-observations", type=int, default=60,
                        help="minimum complete observations required to estimate weights")
    parser.add_argument("--rebalance", choices=("daily", "weekly", "monthly", "quarterly", "yearly"),
                        default="monthly")
    parser.add_argument("--start", default=config.EVAL_START, help="first scored date; earlier data is training only")
    parser.add_argument("--fee-rate", type=float, default=config.LIVE_FEE_RATE,
                        help="fee per unit of traded notional")
    parser.add_argument("--spread-bps", type=float, default=0.0,
                        help="simulated spread assumption in basis points")
    parser.add_argument("--slippage-bps", type=float, default=0.0,
                        help="simulated slippage assumption in basis points")
    parser.add_argument("--initial-capital", type=float, default=100000.0,
                        help="starting portfolio equity")
    parser.add_argument("--cash-rate", type=float, default=config.CASH_RATE,
                        help="annual yield on residual cash")
    parser.add_argument(
        "--benchmark-alignment",
        choices=("strict", "intersection"),
        default="strict",
        help="require benchmark coverage for every portfolio date or explicitly compare common dates only",
    )
    parser.add_argument("--min-weight", type=float, default=0.0)
    parser.add_argument("--max-weight", type=float, default=1.0)
    parser.add_argument("--cash-reserve", type=float, default=0.0,
                        help="minimum fraction held as cash; weight caps can leave more")
    parser.add_argument(
        "--asset-group",
        action="append",
        metavar="TICKER=GROUP",
        help="explicit asset classification; repeat once for each selected ticker",
    )
    parser.add_argument(
        "--group-limit",
        action="append",
        metavar="GROUP=WEIGHT",
        help="maximum group exposure; repeat for each capped group",
    )
    parser.add_argument(
        "--risk-budget",
        action="append",
        metavar="TICKER=SHARE",
        help="custom target risk share; repeat for every asset when --method risk_budget",
    )
    parser.add_argument("--max-position-weight", type=float,
                        help="optional risk-control cap for any active asset position")
    parser.add_argument("--max-exposure", type=float,
                        help="optional gross/net portfolio exposure cap")
    parser.add_argument("--drawdown-reduction", type=float, default=config.LIVE_DRAWDOWN_REDUCTION,
                        help="reduce exposure after this portfolio drawdown")
    parser.add_argument("--no-drawdown-control", action="store_true",
                        help="disable the default portfolio drawdown guard")
    parser.add_argument("--reduced-exposure", type=float, default=0.5,
                        help="exposure multiplier while drawdown protection is active")
    parser.add_argument("--daily-loss-limit", type=float,
                        help="daily return loss threshold; suspension uses prior observations")
    parser.add_argument("--weekly-loss-limit", type=float,
                        help="weekly compounded loss threshold")
    parser.add_argument("--monthly-loss-limit", type=float,
                        help="monthly compounded loss threshold")
    parser.add_argument("--loss-cooldown", type=int, default=1,
                        help="number of subsequent scored periods suspended after a loss breach")
    parser.add_argument("--vol-target", type=float,
                        help="optional annualized portfolio volatility target")
    parser.add_argument("--vol-lookback", type=int, default=20)
    parser.add_argument("--max-holding-period", type=int,
                        help="maximum consecutive periods an asset may be held")
    parser.add_argument("--holding-cooldown", type=int, default=0,
                        help="periods to remain flat after a maximum-holding exit")
    parser.add_argument("--max-hhi", type=float,
                        help="concentration warning threshold for normalized HHI")
    parser.add_argument("--max-abs-correlation", type=float,
                        help="warning threshold for trailing pairwise absolute correlation")
    parser.add_argument("--output", help="optional CSV path for the daily equity and benchmark series")
    args = parser.parse_args(argv)
    tickers = args.tickers or config.LIVE_TICKERS
    try:
        asset_groups = parse_mapping_assignments(args.asset_group, name="asset groups")
        group_limits = parse_mapping_assignments(
            args.group_limit, name="group limits", value_parser=float
        )
        risk_budgets = parse_mapping_assignments(
            args.risk_budget, name="risk budgets", value_parser=float
        )
    except ValueError as exc:
        parser.error(str(exc))
    risk_controls = {}
    if args.max_position_weight is not None or args.max_exposure is not None:
        risk_controls["position_limits"] = PositionLimits(
            max_weight=1.0 if args.max_position_weight is None else args.max_position_weight,
            max_gross_exposure=1.0 if args.max_exposure is None else args.max_exposure,
            max_net_exposure=1.0 if args.max_exposure is None else args.max_exposure,
        )
    if not args.no_drawdown_control and args.drawdown_reduction is not None:
        risk_controls["drawdown"] = DrawdownControl(
            reduction_threshold=args.drawdown_reduction,
            warning_threshold=args.drawdown_reduction / 2,
            reactivation_threshold=args.drawdown_reduction / 2,
            reduced_multiplier=args.reduced_exposure,
        )
    if any(value is not None for value in (
        args.daily_loss_limit, args.weekly_loss_limit, args.monthly_loss_limit
    )):
        defaults = LossLimitControl()
        risk_controls["loss_limits"] = LossLimitControl(
            daily_limit=defaults.daily_limit if args.daily_loss_limit is None else args.daily_loss_limit,
            weekly_limit=defaults.weekly_limit if args.weekly_loss_limit is None else args.weekly_loss_limit,
            monthly_limit=defaults.monthly_limit if args.monthly_loss_limit is None else args.monthly_loss_limit,
            cooldown_periods=args.loss_cooldown,
        )
    if args.vol_target is not None:
        risk_controls["volatility_target"] = VolatilityTargetControl(
            target=args.vol_target, lookback=args.vol_lookback
        )
    if args.max_holding_period is not None:
        risk_controls["holding_period"] = HoldingPeriodControl(
            max_periods=args.max_holding_period, cooldown_periods=args.holding_cooldown
        )
    if args.max_hhi is not None or args.max_abs_correlation is not None:
        risk_controls["concentration"] = ConcentrationControl(
            max_hhi=args.max_hhi, max_abs_correlation=args.max_abs_correlation
        )
    try:
        create_tables()
        result = run_portfolio_research(
            tickers,
            method=args.method,
            lookback=args.lookback,
            min_observations=args.min_observations,
            rebalance=args.rebalance,
            fee_rate=args.fee_rate,
            cash_rate=args.cash_rate,
            costs=ExecutionCostModel(
                commission_percent=args.fee_rate,
                spread_bps=args.spread_bps,
                slippage_bps=args.slippage_bps,
            ),
            initial_capital=args.initial_capital,
            min_weight=args.min_weight,
            max_weight=args.max_weight,
            start=args.start,
            cash_reserve=args.cash_reserve,
            risk_controls=risk_controls,
            asset_groups=asset_groups or None,
            group_limits=group_limits or None,
            risk_budgets=risk_budgets or None,
            benchmark_alignment=args.benchmark_alignment,
        )
    except (ValueError, OSError) as exc:
        print(f"Portfolio research failed: {exc}")
        return 1
    _print_result(result)
    if args.output:
        try:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result["daily"].to_csv(output_path)
        except OSError as exc:
            print(f"Could not write portfolio output: {exc}")
            return 1
        print(f"\nDaily portfolio and benchmark series saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
