from research.strategy_tuning import (
    BASELINES,
    _wins_oos_baseline,
    candidate_parameters,
)


def test_tuning_grids_include_baselines_and_valid_breakout_windows():
    donchian = candidate_parameters("donchian_breakout")
    rsi = candidate_parameters("rsi2_mean_reversion")

    assert BASELINES["donchian_breakout"] in donchian
    assert all(params["exit_window"] < params["entry_window"] for params in donchian)
    assert BASELINES["rsi2_mean_reversion"] in rsi


def test_candidate_promotion_requires_better_sharpe_and_nonworse_luck_consistency():
    baseline = {"values": {
        "sharpe": 0.4,
        "random_p": 0.3,
        "years_good": 6,
        "years_total": 10,
        "stressed_sharpe": 0.1,
    }}
    candidate = {"values": {
        "sharpe": 0.5,
        "random_p": 0.2,
        "years_good": 7,
        "years_total": 10,
        "stressed_sharpe": 0.05,
    }}
    assert _wins_oos_baseline(candidate, baseline)

    candidate["values"]["random_p"] = 0.31
    assert not _wins_oos_baseline(candidate, baseline)
    candidate["values"]["random_p"] = 0.2
    candidate["values"]["years_good"] = 5
    assert not _wins_oos_baseline(candidate, baseline)
