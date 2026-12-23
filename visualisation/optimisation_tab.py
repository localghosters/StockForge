"""Dashboard workspace for strategy research and parameter optimisation."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from optimisation.chronology import ChronologySettings
from optimisation.comparison import rank_experiments
from optimisation.engine import run_experiment
from optimisation.evaluation import BacktestSettings, available_strategies
from optimisation.experiment import ExperimentConfig, make_experiment_id
from optimisation.objectives import ObjectiveSpec, pareto_front
from optimisation.space import SearchSpaceError, search_space_from_dict
from optimisation.store import ExperimentStore


DEFAULT_SPACES = {
    "sma_crossover": {
        "short_window": [10, 20],
        "long_window": [50, 100],
        "adx_min": [None, 20.0],
        "min_gap_atr": [0, 0.5],
        "use_rsi": [False],
        "use_macd": [False],
        "use_volume": [False],
    },
    "trend_filter": {"target_vol": [0.0, 0.10, 0.15], "vol_window": [40, 60], "band": [0.0, 0.05]},
    "trend_breakout": {"entry_window": [10, 20, 40], "exit_window": [5, 10, 20]},
    "mean_reversion": {"rsi_entry": [5, 10, 15], "exit_window": [3, 5, 10]},
    "momentum_12_1": {"lookback": [126, 252], "skip": [0, 21]},
}
DEFAULT_OBJECTIVES = [
    {"metric": "sharpe", "direction": "max", "weight": 1.0},
    {"metric": "max_drawdown", "direction": "max", "weight": 1.0},
]


def _metric_row(label: str, metrics: dict | None) -> dict:
    row = {"Metric": label}
    for key in ("sharpe", "sortino", "calmar", "annual_return", "max_drawdown",
                "volatility", "turnover", "transaction_cost", "exposure"):
        value = (metrics or {}).get(key)
        row[key] = None if value is None else float(value)
    return row


def _pareto_figure(result) -> go.Figure | None:
    objectives = result.config.objectives
    if len(objectives) < 2:
        return None
    rows = [trial for trial in result.trials if trial.status == "completed" and trial.metrics]
    front_indices = set(pareto_front(
        [{"metrics": trial.metrics, "feasible": trial.feasible} for trial in rows],
        objectives,
    ))
    objective_a, objective_b = objectives[0], objectives[1]
    x = [float(trial.metrics[objective_a.metric]) for trial in rows]
    y = [float(trial.metrics[objective_b.metric]) for trial in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[x[i] for i in range(len(rows)) if i not in front_indices],
        y=[y[i] for i in range(len(rows)) if i not in front_indices],
        mode="markers", name="Trials",
        text=[json.dumps(rows[i].params, sort_keys=True) for i in range(len(rows)) if i not in front_indices],
    ))
    front = sorted(front_indices, key=lambda i: x[i])
    fig.add_trace(go.Scatter(
        x=[x[i] for i in front], y=[y[i] for i in front],
        mode="markers+lines", name="Pareto front",
        marker=dict(size=11, symbol="diamond"),
        text=[json.dumps(rows[i].params, sort_keys=True) for i in front],
    ))
    if result.selected_params is not None:
        selected_x = float(result.validation_metrics[objective_a.metric])
        selected_y = float(result.validation_metrics[objective_b.metric])
        fig.add_trace(go.Scatter(
            x=[selected_x], y=[selected_y], mode="markers", name="Selected",
            marker=dict(size=14, symbol="star", color="gold"),
            text=[json.dumps(result.selected_params, sort_keys=True)],
        ))
    fig.update_layout(
        height=420,
        title=f"Pareto front: {objective_a.metric} vs {objective_b.metric} (validation folds)",
        xaxis_title=f"{objective_a.metric} ({objective_a.direction})",
        yaxis_title=f"{objective_b.metric} ({objective_b.direction})",
    )
    return fig


def _render_result(result) -> None:
    st.subheader("Experiment result")
    if result.status == "failed":
        st.error("Optimisation failed. See errors below.")
    else:
        st.success(f"Status: {result.status}")
    for warning in result.warnings:
        st.warning(warning)
    for error in result.errors:
        st.error(error)
    if result.early_stop_reason:
        st.info(f"Early stop: {result.early_stop_reason}")
    if result.selected_params is not None:
        st.markdown("**Selected parameters** (chosen on validation folds only):")
        st.json(result.selected_params)
    left, right = st.columns(2)
    with left:
        st.markdown("**Validation metrics (used for selection — not out-of-sample evidence)**")
        st.dataframe(pd.DataFrame([
            _metric_row("Validation", result.validation_metrics)
        ]), hide_index=True, use_container_width=True)
    with right:
        st.markdown("**Final test metrics (held out; not used to select parameters)**")
        st.dataframe(pd.DataFrame([
            _metric_row("Final test", result.test_metrics)
        ]), hide_index=True, use_container_width=True)
    st.caption(
        "Validation metrics include parameter-selection bias. The final test period was evaluated once "
        "after selection. Historical results do not guarantee future returns."
    )

    trials = result.trial_dicts()
    if trials:
        st.markdown("**Trials**")
        trial_frame = pd.DataFrame([
            {
                "trial": trial["index"],
                "status": trial["status"],
                "score": trial["score"],
                "sharpe": (trial.get("metrics") or {}).get("sharpe"),
                "max_drawdown": (trial.get("metrics") or {}).get("max_drawdown"),
                "turnover": (trial.get("metrics") or {}).get("turnover"),
                "params": json.dumps(trial["params"], sort_keys=True),
                "error": trial.get("error"),
            }
            for trial in trials
        ])
        st.dataframe(trial_frame, hide_index=True, use_container_width=True)

    figure = _pareto_figure(result)
    if figure is not None:
        st.plotly_chart(figure, use_container_width=True, key="optimisation_pareto")

    if result.robustness:
        st.markdown("**Robustness and sensitivity**")
        sensitivity = result.robustness.get("parameter_sensitivity") or {}
        if sensitivity.get("rows"):
            st.markdown("Parameter sensitivity (adjacent values, validation folds):")
            st.dataframe(pd.DataFrame(sensitivity["rows"]), hide_index=True, use_container_width=True)
        cost_rows = result.robustness.get("cost_sensitivity")
        if isinstance(cost_rows, list) and cost_rows:
            st.markdown("Transaction-cost sensitivity (final test period):")
            frame = pd.DataFrame(cost_rows)
            st.dataframe(frame, hide_index=True, use_container_width=True)
            completed = frame[frame["status"] == "completed"]
            if len(completed):
                fig = go.Figure(go.Scatter(
                    x=completed["fee_rate"], y=completed["sharpe"],
                    mode="lines+markers", name="Sharpe",
                ))
                fig.update_layout(height=300, title="Cost sensitivity", xaxis_title="Fee rate", yaxis_title="Sharpe")
                st.plotly_chart(fig, use_container_width=True, key="optimisation_cost")
        slippage_rows = result.robustness.get("slippage_sensitivity")
        if isinstance(slippage_rows, list) and slippage_rows:
            st.markdown("Slippage sensitivity (final test period):")
            st.dataframe(pd.DataFrame(slippage_rows), hide_index=True, use_container_width=True)
        period_rows = result.robustness.get("period_comparison")
        if isinstance(period_rows, list) and period_rows:
            st.markdown("Market-period comparison (final test period segments):")
            st.dataframe(pd.DataFrame([
                {"period": row["period"], "start": row["start"], "end": row["end"],
                 **{k: row["metrics"].get(k) for k in ("sharpe", "total_return", "max_drawdown")}}
                for row in period_rows
            ]), hide_index=True, use_container_width=True)
        degradation = result.robustness.get("out_of_sample_degradation") or {}
        if degradation.get("metrics"):
            st.markdown("Validation-to-test degradation (descriptive):")
            st.dataframe(pd.DataFrame([
                {"metric": name, **values} for name, values in degradation["metrics"].items()
            ]), hide_index=True, use_container_width=True)
        portfolio = result.robustness.get("portfolio_context") or {}
        if portfolio.get("available"):
            st.markdown("Portfolio context (equal-weight across experiment assets, final test period):")
            st.dataframe(pd.DataFrame([
                {"Metric": key, "Value": value}
                for key, value in portfolio.get("metrics", {}).items()
                if isinstance(value, (int, float))
            ]), hide_index=True, use_container_width=True)

    if result.nested_walk_forward:
        st.markdown("**Nested walk-forward folds (research period only)**")
        st.dataframe(pd.DataFrame([
            {
                "fold": fold["fold"],
                "validation": f"{fold['validation']['start'][:10]} to {fold['validation']['end'][:10]}",
                "test": f"{fold['test']['start'][:10]} to {fold['test']['end'][:10]}",
                "selected_params": json.dumps(fold.get("selected_params"), sort_keys=True),
                "test_sharpe": (fold.get("test_metrics") or {}).get("sharpe"),
            }
            for fold in result.nested_walk_forward
        ]), hide_index=True, use_container_width=True)

    st.download_button(
        "Download experiment JSON",
        data=json.dumps(result.to_dict(), indent=2, sort_keys=True, default=str),
        file_name=f"{result.config.experiment_id}.json",
        mime="application/json",
        key="optimisation_download",
    )


def render_optimisation_tab(tickers, eval_start, capital, fee, borrow, short, cash_rate, fill,
                            load_ticker) -> None:
    """Render the optimisation workspace. Creates research records only, never orders."""
    st.subheader("Strategy research & optimisation")
    st.caption(
        "Search parameter configurations using StockForge's existing strategies and backtest engine. "
        "Parameters are selected on research validation folds; the final test period is held out and "
        "scored once. Execution costs, slippage, liquidity and fill rules follow the configured settings. "
        "This workspace places no orders and does not promote strategies into paper trading."
    )
    store = ExperimentStore()
    strategies = list(available_strategies())
    default_strategy = "sma_crossover" if "sma_crossover" in strategies else strategies[0]
    left, right = st.columns([1, 1])
    with left:
        strategy = st.selectbox(
            "Strategy", strategies, index=strategies.index(default_strategy),
            key="optimisation_strategy",
        )
    with right:
        default_assets = [t for t in tickers if t] or ["SPY"]
        assets = st.multiselect(
            "Assets", options=sorted(set(default_assets + ["SPY", "QQQ", "TLT", "GLD"])),
            default=default_assets[:1], key="optimisation_assets",
        )
    default_space = DEFAULT_SPACES.get(strategy, {})
    space_text = st.text_area(
        "Search space (JSON: parameter -> allowed values or range)",
        value=json.dumps(default_space, indent=2),
        height=160,
        key="optimisation_space",
    )
    objectives_text = st.text_area(
        "Objectives (JSON list: metric, direction, weight, optional minimum/maximum)",
        value=json.dumps(DEFAULT_OBJECTIVES, indent=2),
        height=130,
        key="optimisation_objectives",
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        algorithm = st.selectbox(
            "Algorithm", ["grid", "random", "bayesian", "walk_forward"], key="optimisation_algorithm"
        )
    with c2:
        budget = st.number_input("Budget (maximum evaluations)", 1, 200, 8, key="optimisation_budget")
    with c3:
        seed = st.number_input("Random seed", 0, 2_000_000_000, 42, key="optimisation_seed")
    with c4:
        validation_folds = st.number_input("Validation folds", 1, 10, 2, key="optimisation_folds")
    d1, d2, d3 = st.columns(3)
    with d1:
        start_date = st.date_input(
            "Data start", pd.to_datetime("2018-01-01").date(), key="optimisation_start"
        )
    with d2:
        test_start = st.date_input(
            "Final test start (held out)", pd.to_datetime("2023-01-01").date(), key="optimisation_test_start"
        )
    with d3:
        validation_size = st.number_input("Validation window (days)", 10, 500, 60, key="optimisation_val_size")
    use_robustness = st.checkbox(
        "Run sensitivity and robustness analysis", value=True, key="optimisation_robustness"
    )

    if st.button("Run optimisation", type="primary", key="optimisation_run"):
        try:
            if not assets:
                raise ValueError("select at least one asset")
            space = search_space_from_dict(json.loads(space_text))
            objective_data = json.loads(objectives_text)
            if not isinstance(objective_data, list) or not objective_data:
                raise ValueError("objectives must be a non-empty JSON list")
            objectives = tuple(ObjectiveSpec(
                metric=str(item.get("metric")),
                direction=str(item.get("direction", "max")),
                weight=float(item.get("weight", 1.0)),
                minimum=item.get("minimum"),
                maximum=item.get("maximum"),
            ) for item in objective_data)
            config = ExperimentConfig(
                experiment_id=make_experiment_id("ui"),
                name=f"{strategy} research ({', '.join(assets)})",
                strategy=strategy,
                search_space=space,
                assets=tuple(assets),
                start=start_date.isoformat(),
                end=None,
                backtest=BacktestSettings(
                    initial_capital=float(capital), fee_rate=float(fee), borrow_rate=float(borrow),
                    cash_rate=float(cash_rate), fill=fill, allow_short=bool(short),
                ),
                chronology=ChronologySettings(
                    test_start=test_start.isoformat(),
                    n_validation_folds=int(validation_folds),
                    validation_size=int(validation_size),
                ),
                objectives=objectives,
                algorithm=algorithm,
                budget=int(budget),
                seed=int(seed),
                robustness=bool(use_robustness),
            )
            prices = {}
            with st.spinner("Loading price history..."):
                for asset in assets:
                    frame = load_ticker(asset, start_date.isoformat(), None)
                    if frame is None or frame.empty:
                        raise ValueError(f"no price history for {asset}")
                    prices[asset] = frame
            progress_bar = st.progress(0, text="Starting optimisation...")

            def update(trial, done, total):
                progress_bar.progress(
                    min(1.0, done / max(1, total)),
                    text=f"Trial {done}/{total}: {trial.status} ({json.dumps(trial.params, sort_keys=True)})",
                )

            result = run_experiment(config, prices, store=store, progress=update)
            progress_bar.progress(1.0, text=f"Finished: {result.status}")
            st.session_state["optimisation_result"] = result
        except (ValueError, SearchSpaceError, json.JSONDecodeError) as exc:
            st.error(f"Optimisation failed: {exc}")

    result = st.session_state.get("optimisation_result")
    if result is not None:
        _render_result(result)

    st.markdown("**Recent experiments**")
    try:
        recent = store.list_experiments(limit=10)
    except Exception as exc:  # database access error must be visible to the user
        st.warning(f"Could not read experiment history: {exc}")
        recent = []
    if not recent:
        st.caption("No experiments recorded yet.")
    else:
        ranked = rank_experiments(recent, metric="sharpe", source="test_metrics")
        st.dataframe(pd.DataFrame([
            {
                "experiment_id": row["experiment_id"],
                "name": row["name"],
                "strategy": row["strategy"],
                "status": row["status"],
                "selected_params": json.dumps(row.get("selected_params"), sort_keys=True),
                "validation_sharpe": (row.get("validation_metrics") or {}).get("sharpe"),
                "final_test_sharpe": (row.get("test_metrics") or {}).get("sharpe"),
            }
            for row in ranked
        ]), hide_index=True, use_container_width=True)
        st.caption("Validation and final-test columns are shown separately and are not mixed.")
