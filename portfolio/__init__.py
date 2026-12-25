import secretshield


def __getattr__(name):
    if name in {"PortfolioEngineConfig", "PortfolioEngineV3", "historical_tail_risk"}:
        from importlib import import_module

        return getattr(import_module("portfolio.engine_v3"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["PortfolioEngineConfig", "PortfolioEngineV3", "historical_tail_risk"]
