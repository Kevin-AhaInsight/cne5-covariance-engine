"""CNE5 Daily Covariance Matrix Engine — Barra-style factor risk model.

Usage
-----
One-liner::

    from covariance_engine import compute_covariance
    Sigma, X, F, sigma, codes = compute_covariance("2026-07-25")

Object-oriented::

    from covariance_engine import CovEngine
    engine = CovEngine()
    Sigma = engine.get_stock_cov("2026-07-25")
    F     = engine.get_factor_cov("2026-07-25")

CLI::

    python -m covariance_engine --date 2026-07-25
"""
from covariance_engine.cov_engine import CovEngine, synthesize_stock_covariance
from covariance_engine.errors import RiskModelInputError, RiskModelNumericalError
from covariance_engine.pipeline import (
    FACTOR_NAMES, compute_covariance, get_latest, get_latest_semi_vol,
    get_closing_prices, save_outputs,
)

__version__ = "0.3.0"
__all__ = [
    "CovEngine",
    "FACTOR_NAMES",
    "compute_covariance",
    "get_latest",
    "get_latest_semi_vol",
    "get_closing_prices",
    "save_outputs",
    "synthesize_stock_covariance",
    "RiskModelInputError",
    "RiskModelNumericalError",
]
