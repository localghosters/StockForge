"""Independent checks of StockForge calculations with optional FOSS libraries."""

import numpy as np
import pandas as pd

from portfolio.allocation import allocate_weights
from portfolio.annualization import periods_per_year
from portfolio.metrics import max_drawdown, sharpe_ratio

INSTALL = "pip install -r requirements-optional.txt"


class OptionalDependencyError(ImportError):
    pass


def check_metrics(equity: pd.Series) -> pd.DataFrame:
    """Compare Sharpe ratio and maximum drawdown with empyrical-reloaded (Apache-2.0)."""
    try:
        import empyrical
    except ImportError as exc:
        raise OptionalDependencyError(f"empyrical-reloaded is not installed: {INSTALL}") from exc
    returns = equity.pct_change().dropna()
    rows = {
        "sharpe_ratio": (sharpe_ratio(returns),
                         empyrical.sharpe_ratio(returns, annualization=periods_per_year())),
        "max_drawdown": (max_drawdown(equity), empyrical.max_drawdown(returns)),
    }
    table = pd.DataFrame(rows, index=["stockforge", "empyrical"]).T.astype(float)
    table["difference"] = table["stockforge"] - table["empyrical"]
    return table


def check_min_variance(returns: pd.DataFrame) -> pd.DataFrame:
    """Compare long-only minimum-variance weights with PyPortfolioOpt (MIT).

    Both use the sample covariance, so small differences are solver tolerance.
    """
    try:
        from pypfopt import EfficientFrontier
    except ImportError as exc:
        raise OptionalDependencyError(f"PyPortfolioOpt is not installed: {INSTALL}") from exc
    ours = pd.Series(allocate_weights(returns, method="minimum_variance", covariance_ridge=0.0))
    frontier = EfficientFrontier(None, returns.cov(), weight_bounds=(0, 1))
    theirs = pd.Series(frontier.min_volatility())
    table = pd.DataFrame({"stockforge": ours.reindex(returns.columns).astype(float),
                          "pypfopt": theirs.reindex(returns.columns).astype(float)})
    table["difference"] = np.round(table["stockforge"] - table["pypfopt"], 8)
    return table
