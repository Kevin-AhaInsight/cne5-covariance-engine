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
    Sigma = (Sigma + Sigma.T) / 2.0
    # Ridge for numerical stability — MC OBA produces extreme eigenvalue
    # ratios that can cause eigendecomposition to fail.
    Sigma += np.eye(N) * 1e-8
    return Sigma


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
        """Run the full six-module pipeline for *end_date*."""
        from covariance_engine.pipeline import compute_covariance

        start = time.time()
        n_stocks = 0
        status = "OK"

        try:
            Sigma, X, F, sigma, codes = compute_covariance(end_date)
            n_stocks = X.shape[0]

            self._save_npy("exposures", end_date, X)
            self._save_npy("factor_cov", end_date, F)
            self._save_npy("specific_risk", end_date, sigma)
            self._save_npy("stock_cov", end_date, Sigma)

        except Exception as exc:
            status = f"FAILED: {exc}"
            raise
        finally:
            elapsed = time.time() - start
            self._log_compute(end_date, status, n_stocks, 42, elapsed)
