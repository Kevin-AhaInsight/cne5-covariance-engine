"""Module 6: Stock covariance synthesis and external API.

Synthesises the full stock-level covariance matrix:

    Sigma = X @ F @ X^T + diag(sigma^2)

and provides the CovEngine class as the main entry point for the system.
"""

from __future__ import annotations

import os
import time
import sqlite3
from datetime import datetime
from typing import Optional

import numpy as np
import polars as pl


# ---------------------------------------------------------------------------
# Pure function
# ---------------------------------------------------------------------------


def synthesize_stock_covariance(
    exposures: np.ndarray,
    factor_cov: np.ndarray,
    specific_risk: np.ndarray,
) -> np.ndarray:
    """Synthesise the stock-level covariance matrix.

    ``Sigma = X @ F @ X^T + diag(sigma^2)``

    Parameters
    ----------
    exposures : np.ndarray
        (N, K) factor exposure matrix.
    factor_cov : np.ndarray
        (K, K) factor covariance matrix.
    specific_risk : np.ndarray
        (N,) specific (idiosyncratic) risk vector (standard deviations).

    Returns
    -------
    np.ndarray
        (N, N) symmetric positive-definite stock covariance matrix.

    Raises
    ------
    ValueError
        If matrix dimensions are incompatible.
    """
    exposures = np.asarray(exposures, dtype=np.float64)
    factor_cov = np.asarray(factor_cov, dtype=np.float64)
    specific_risk = np.asarray(specific_risk, dtype=np.float64)

    N, K = exposures.shape
    if factor_cov.shape != (K, K):
        raise ValueError(
            f"factor_cov shape {factor_cov.shape} does not match "
            f"expected ({K}, {K})"
        )
    if specific_risk.shape != (N,):
        raise ValueError(
            f"specific_risk shape {specific_risk.shape} does not match "
            f"expected ({N},)"
        )

    systematic = exposures @ factor_cov @ exposures.T
    Sigma = systematic + np.diag(specific_risk ** 2)
    # Enforce exact symmetry (numerical safety)
    return (Sigma + Sigma.T) / 2.0


# ---------------------------------------------------------------------------
# CovEngine — main entry point
# ---------------------------------------------------------------------------


class CovEngine:
    """Main entry point for the CNE5 covariance matrix system.

    Usage
    -----
    >>> engine = CovEngine()
    >>> Sigma = engine.get_stock_cov("2024-06-24")

    By default the engine checks for pre-computed Parquet/NPY results in
    ``<project_root>/data/``.  If results for the requested date are not
    found it runs the full six-module pipeline.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        data_dir: str = "data",
    ) -> None:
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "config.yaml")

        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self._config_path = config_path

        # Project root is the parent of the covariance_engine package
        self._project_root = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..")
        )
        self._data_dir = os.path.join(self._project_root, data_dir)
        os.makedirs(self._data_dir, exist_ok=True)

        # Initialise SQLite metadata database
        self._db_path = os.path.join(self._data_dir, "cov_engine.db")
        self._init_db()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Create the SQLite metadata table if it does not exist."""
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS compute_log (
                    date            TEXT PRIMARY KEY,
                    status          TEXT NOT NULL,
                    n_stocks        INTEGER DEFAULT 0,
                    n_factors       INTEGER DEFAULT 0,
                    compute_time_sec REAL DEFAULT 0.0
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _subdir_path(self, subdir: str) -> str:
        """Return the absolute path to *subdir* under data_dir (create it)."""
        p = os.path.join(self._data_dir, subdir)
        os.makedirs(p, exist_ok=True)
        return p

    def _save_npy(self, subdir: str, date: str, arr: np.ndarray) -> None:
        """Save a NumPy array to ``data/<subdir>/<date>.npy``."""
        path = os.path.join(self._subdir_path(subdir), f"{date}.npy")
        np.save(path, arr)

    def _load_npy(self, subdir: str, date: str) -> np.ndarray:
        """Load a NumPy array from ``data/<subdir>/<date>.npy``."""
        path = os.path.join(self._data_dir, subdir, f"{date}.npy")
        return np.load(path)

    def _check_exists(self, subdir: str, date: str) -> bool:
        """Return ``True`` if ``data/<subdir>/<date>.npy`` exists."""
        return os.path.isfile(
            os.path.join(self._data_dir, subdir, f"{date}.npy")
        )

    def _latest_compute_date(self) -> Optional[str]:
        """Return the most recent date with a successful compute_log entry."""
        conn = sqlite3.connect(self._db_path)
        try:
            row = conn.execute(
                "SELECT date FROM compute_log "
                "WHERE status = 'OK' ORDER BY date DESC LIMIT 1"
            ).fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def _log_compute(
        self,
        date: str,
        status: str,
        n_stocks: int,
        n_factors: int,
        elapsed: float,
    ) -> None:
        """Insert or update the compute_log entry for *date*."""
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(
                "INSERT OR REPLACE INTO compute_log VALUES (?, ?, ?, ?, ?)",
                (date, status, n_stocks, n_factors, elapsed),
            )
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Public getter methods
    # ------------------------------------------------------------------

    def get_stock_cov(self, date: Optional[str] = None) -> np.ndarray:
        """Get the (N, N) stock covariance matrix for *date*."""
        date = date or self._latest_compute_date()
        if date is None:
            raise ValueError(
                "No computed data available.  Call _run_pipeline() first."
            )
        if not self._check_exists("stock_cov", date):
            self._run_pipeline(date)
        return self._load_npy("stock_cov", date)

    def get_factor_cov(self, date: Optional[str] = None) -> np.ndarray:
        """Get the (K, K) factor covariance matrix for *date*."""
        date = date or self._latest_compute_date()
        if date is None:
            raise ValueError("No computed data available.")
        if not self._check_exists("factor_cov", date):
            self._run_pipeline(date)
        return self._load_npy("factor_cov", date)

    def get_specific_risk(self, date: Optional[str] = None) -> np.ndarray:
        """Get the (N,) specific risk vector for *date*."""
        date = date or self._latest_compute_date()
        if date is None:
            raise ValueError("No computed data available.")
        if not self._check_exists("specific_risk", date):
            self._run_pipeline(date)
        return self._load_npy("specific_risk", date)

    def get_exposures(self, date: Optional[str] = None) -> np.ndarray:
        """Get the (N, K) factor exposure matrix for *date*."""
        date = date or self._latest_compute_date()
        if date is None:
            raise ValueError("No computed data available.")
        if not self._check_exists("exposures", date):
            self._run_pipeline(date)
        return self._load_npy("exposures", date)

    def get_risk_decomp(
        self,
        weights: np.ndarray,
        date: Optional[str] = None,
    ) -> dict[str, float]:
        """Decompose portfolio risk into factor and specific components.

        Parameters
        ----------
        weights : np.ndarray
            (N,) portfolio weight vector (need not sum to 1).
        date : str or None
            Date string ``"YYYY-MM-DD"``.  ``None`` defaults to the latest.

        Returns
        -------
        dict
            ``{"total_risk": ..., "factor_risk": ..., "specific_risk": ...}``
            All values are daily standard deviations (not annualised).
        """
        Sigma = self.get_stock_cov(date)
        total_var = weights @ Sigma @ weights
        total_risk = float(np.sqrt(total_var))

        X = self.get_exposures(date)
        F = self.get_factor_cov(date)
        sigma = self.get_specific_risk(date)

        factor_var = weights @ X @ F @ X.T @ weights
        factor_risk = float(np.sqrt(factor_var))

        specific_var = float(np.sum((weights * sigma) ** 2))
        specific_risk_val = float(np.sqrt(specific_var))

        return {
            "total_risk": total_risk,
            "factor_risk": factor_risk,
            "specific_risk": specific_risk_val,
        }

    # ------------------------------------------------------------------
    # Pipeline orchestrator
    # ------------------------------------------------------------------

    def _run_pipeline(self, end_date: str) -> None:
        """Run the full six-module pipeline for *end_date*.

        All intermediate outputs are saved to ``data/<subdir>/<date>.npy``.
        A record is written to the SQLite ``compute_log`` table on completion
        (or failure).
        """
        start = time.time()
        n_stocks = 0
        n_factors = 42
        status = "OK"

        try:
            # Delay imports so the module can be imported without triggering
            # baostock login or heavy dependency chains at init time.
            from covariance_engine.data_loader import DataLoader
            from covariance_engine.exposure import compute_exposures
            from covariance_engine.factor_return import (
                daily_cross_sectional_regression,
            )
            from covariance_engine.factor_cov import compute_factor_covariance
            from covariance_engine.specific_risk import compute_specific_risk

            # ------------------------------------------------------------------
            # Module 1 — Data loading
            # ------------------------------------------------------------------
            loader = DataLoader(config_path=self._config_path)
            data = loader.load_all(end_date)
            price_df: pl.DataFrame = data["price"]
            fundamental_df: pl.DataFrame = data["fundamental"]
            industry_df: pl.DataFrame = data["industry"]

            if len(price_df) == 0:
                raise ValueError(
                    f"No price data loaded for end_date={end_date}"
                )

            latest_date = price_df["date"].max()

            # Sort by code to obtain a deterministic stock ordering
            price_df_sorted = price_df.sort(["code", "date"])

            # Merge market-cap data into price_df for the style factor
            # computations (compute_size, etc. expect 总市值 in the price df).
            if "总市值" not in price_df_sorted.columns:
                if "total_market_cap" in fundamental_df.columns:
                    mcap_df = (
                        fundamental_df.rename(
                            {"total_market_cap": "总市值"}
                        )
                        .select(["date", "code", "总市值"])
                    )
                    price_df_sorted = price_df_sorted.join(
                        mcap_df, on=["date", "code"], how="left"
                    )
                else:
                    # Fallback: use close price as a rough proxy so that
                    # the pipeline does not crash immediately.
                    price_df_sorted = price_df_sorted.with_columns(
                        pl.col("close").alias("总市值")
                    )

            # ------------------------------------------------------------------
            # Module 2 — Factor exposures
            # ------------------------------------------------------------------
            exposures = compute_exposures(
                price_df_sorted, fundamental_df, industry_df
            )
            n_stocks = exposures.shape[0]
            self._save_npy("exposures", end_date, exposures)

            # ------------------------------------------------------------------
            # Build aligned daily-returns matrix (T, N)
            #
            # The stock ordering in *exposures* is determined by the internal
            # logic of compute_exposures (which sorts by code when the input
            # price_df is sorted).  We extract the stock codes independently
            # from the same sorted price_df to build the returns matrix in
            # the same order.
            # ------------------------------------------------------------------
            stock_codes = (
                price_df_sorted.filter(pl.col("date") == latest_date)
                .select("code")
                .unique()
            )["code"].to_list()
            dates = sorted(
                price_df_sorted["date"].unique().to_list()
            )
            T = len(dates)
            N = len(stock_codes)
            code_to_idx = {c: i for i, c in enumerate(stock_codes)}

            daily_returns = np.full((T, N), np.nan, dtype=np.float64)
            mcap_latest = np.zeros(N, dtype=np.float64)

            for t, d in enumerate(dates):
                day_df = price_df_sorted.filter(pl.col("date") == d)
                for row_dict in day_df.to_dicts():
                    code = row_dict["code"]
                    ret = row_dict.get("daily_return", np.nan)
                    idx = code_to_idx.get(code)
                    if idx is not None:
                        daily_returns[t, idx] = ret
                        if d == latest_date:
                            mcap_latest[idx] = row_dict.get("总市值", 0.0)

            # ------------------------------------------------------------------
            # Module 3 — Cross-sectional regression (factor returns)
            # ------------------------------------------------------------------
            factor_returns, specific_returns = (
                daily_cross_sectional_regression(
                    daily_returns, exposures, mcap_latest
                )
            )
            self._save_npy(
                "factor_returns/factor", end_date, factor_returns
            )
            self._save_npy(
                "factor_returns/specific", end_date, specific_returns
            )

            # Filter to days where the regression succeeded
            valid_mask = ~np.isnan(factor_returns[:, 0])
            fr_valid = factor_returns[valid_mask]
            sr_valid = specific_returns[valid_mask]

            if len(fr_valid) < 10:
                raise ValueError(
                    f"Only {len(fr_valid)} valid days of factor returns "
                    f"(need at least 10 for covariance estimation)"
                )

            # ------------------------------------------------------------------
            # Module 4 — Factor covariance matrix
            # ------------------------------------------------------------------
            factor_cov = compute_factor_covariance(fr_valid)
            self._save_npy("factor_cov", end_date, factor_cov)

            # ------------------------------------------------------------------
            # Module 5 — Specific (idiosyncratic) risk
            # ------------------------------------------------------------------
            specific_risk = compute_specific_risk(
                sr_valid, mcap_latest
            )
            self._save_npy("specific_risk", end_date, specific_risk)

            # ------------------------------------------------------------------
            # Module 6 — Stock covariance synthesis
            # ------------------------------------------------------------------
            stock_cov = synthesize_stock_covariance(
                exposures, factor_cov, specific_risk
            )
            self._save_npy("stock_cov", end_date, stock_cov)

        except Exception as exc:
            status = f"FAILED: {exc}"
            raise
        finally:
            elapsed = time.time() - start
            self._log_compute(
                end_date, status, n_stocks, n_factors, elapsed
            )
