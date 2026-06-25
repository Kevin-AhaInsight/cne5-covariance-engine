# covariance_engine/data_loader.py
"""Module 1: Data loader — fetches price, fundamental, and industry data from baostock.

Outputs three Polars DataFrames saved as Parquet files in data/raw/:
- price:      Daily OHLCV data with computed daily_return
- fundamental: Market cap data (circulating and total)
- industry:    Stock-to-Shenwan-industry mapping
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Optional

import baostock as bs
import polars as pl


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------

def clean_suspend_returns(df: pl.DataFrame) -> pl.DataFrame:
    """Mark suspended-day returns as NaN (zero volume → NaN return).

    Adds a ``daily_return`` column: ``close / preclose - 1`` when volume > 0,
    ``NaN`` when volume == 0.

    Parameters
    ----------
    df : pl.DataFrame
        Must contain columns ``close``, ``preclose``, ``volume``.

    Returns
    -------
    pl.DataFrame
        Input DataFrame with new ``daily_return`` column.
    """
    return df.with_columns(
        pl.when(pl.col("volume") > 0)
        .then(pl.col("close") / pl.col("preclose") - 1.0)
        .otherwise(None)
        .alias("daily_return")
    )


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    """Load price, fundamental, and industry data from baostock.

    Parameters
    ----------
    config_path : str or None
        Path to the YAML configuration file.  Defaults to ``config.yaml``
        in the same directory as this module.
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "config.yaml")

        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        data_cfg = self.config["data"]
        self.history_days: int = data_cfg["history_days"]
        self.min_listed_days: int = data_cfg["min_listed_days"]
        self.exclude_st: bool = data_cfg.get("exclude_st", True)

        # Project root is the parent of the covariance_engine package directory
        self._project_root = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..")
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def load_all(self, end_date: str) -> dict[str, pl.DataFrame]:
        """Load price, fundamental, and industry data from baostock.

        Parameters
        ----------
        end_date : str
            End date in ``"YYYY-MM-DD"`` format.

        Returns
        -------
        dict[str, pl.DataFrame]
            Dictionary with keys ``"price"``, ``"fundamental"``, ``"industry"``,
            each mapping to a Polars DataFrame.
        """
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"baostock login failed: {lg.error_msg}")

        try:
            # 1. Discover tradable stock codes
            stock_codes = self._get_tradable_stocks(end_date)

            # 2. Remove ST / *ST stocks
            if self.exclude_st:
                stock_codes = self._filter_st_stocks(stock_codes)

            # 3. Query K-line (daily price/volume) for each stock
            price_dfs: list[pl.DataFrame] = []
            for code in stock_codes:
                df = self._query_kline(code, end_date)
                if df is not None and len(df) > 0:
                    price_dfs.append(df)

            if price_dfs:
                price_df = pl.concat(price_dfs)
                price_df = clean_suspend_returns(price_df)
                price_df = self._filter_min_listed(price_df)
            else:
                # Empty schema matching expected columns
                price_df = pl.DataFrame(schema={
                    "date": pl.Utf8,
                    "code": pl.Utf8,
                    "open": pl.Float64,
                    "high": pl.Float64,
                    "low": pl.Float64,
                    "close": pl.Float64,
                    "preclose": pl.Float64,
                    "volume": pl.Float64,
                    "amount": pl.Float64,
                    "turn": pl.Float64,
                    "daily_return": pl.Float64,
                })

            # 4. Load industry classification
            industry_df = self._load_industry(stock_codes)

            # 5. Compute / load fundamental (market cap) data
            fundamental_df = self._load_fundamental(price_df)

            # 6. Persist to Parquet
            self._save_parquet(price_df, fundamental_df, industry_df, end_date)

            return {
                "price": price_df,
                "fundamental": fundamental_df,
                "industry": industry_df,
            }

        finally:
            bs.logout()

    # ------------------------------------------------------------------
    # Private helpers — baostock interaction
    # ------------------------------------------------------------------

    def _get_tradable_stocks(self, end_date: str) -> list[str]:
        """Return codes of stocks with normal trading status on *end_date*.

        Uses ``bs.query_all_stock`` which returns codes for every stock that
        was ever listed up to *end_date*.  We keep only those whose
        tradeStatus is ``"1"`` (normal trading).
        """
        rs = bs.query_all_stock(end_date)
        codes: list[str] = []
        while rs.next():
            row = rs.get_row_data()
            if len(row) >= 2 and row[1] == "1":
                codes.append(row[0])
        return codes

    def _filter_st_stocks(self, codes: list[str]) -> list[str]:
        """Return only codes whose stock name does **not** contain ST/*ST."""
        clean: list[str] = []
        for code in codes:
            rs = bs.query_stock_basic(code)
            if rs.error_code == "0" and rs.next():
                row = rs.get_row_data()
                code_name = row[1] if len(row) > 1 else ""
                if "ST" not in code_name and "*ST" not in code_name:
                    clean.append(code)
            else:
                # If we cannot fetch basic info, exclude the stock
                continue
        return clean

    def _query_kline(self, code: str, end_date: str) -> Optional[pl.DataFrame]:
        """Fetch daily K-line for a single stock, return Polars DataFrame.

        Returns ``None`` when the query fails or no data is returned.
        """
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_dt = end_dt - timedelta(days=self.history_days * 2)
        start_date = start_dt.strftime("%Y-%m-%d")

        fields = (
            "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus"
        )
        rs = bs.query_history_k_data_plus(
            code, fields,
            start_date=start_date, end_date=end_date,
            frequency="d", adjustflag="3",
        )

        if rs.error_code != "0":
            return None

        rows: list[list[str]] = []
        while rs.next():
            rows.append(rs.get_row_data())

        if not rows:
            return None

        # Baostock returns all values as strings; Polars will coerce to float.
        df = pl.DataFrame(
            data=rows,
            orient="row",
            schema={
                "date": pl.Utf8,
                "code": pl.Utf8,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "preclose": pl.Float64,
                "volume": pl.Float64,
                "amount": pl.Float64,
                "turn": pl.Float64,
                "tradestatus": pl.Utf8,
            },
        )

        # Keep only normal-trading days, then drop the tradestatus column
        df = df.filter(pl.col("tradestatus") == "1")
        return df.select(pl.exclude("tradestatus"))

    # ------------------------------------------------------------------
    # Data filtering
    # ------------------------------------------------------------------

    def _filter_min_listed(self, df: pl.DataFrame) -> pl.DataFrame:
        """Remove stocks with fewer than ``min_listed_days`` observations."""
        counts = df.group_by("code").agg(pl.len().alias("n_obs"))
        valid_codes = counts.filter(
            pl.col("n_obs") >= self.min_listed_days
        )["code"].to_list()
        return df.filter(pl.col("code").is_in(valid_codes))

    # ------------------------------------------------------------------
    # Industry & fundamental loading
    # ------------------------------------------------------------------

    def _load_industry(self, codes: list[str]) -> pl.DataFrame:
        """Load Shenwan (SW) industry classification for each stock code."""
        rows: list[dict[str, str]] = []
        for code in codes:
            rs = bs.query_stock_industry(code)
            if rs.error_code == "0" and rs.next():
                row = rs.get_row_data()
                # row: [code, industry_name, classification]
                # Keep any row where industryClassification is SW or unspecified
                industry = row[1] if len(row) > 1 else ""
                rows.append({"code": row[0], "industry": industry})
        return pl.DataFrame(
            rows,
            schema={"code": pl.Utf8, "industry": pl.Utf8},
        )

    def _load_fundamental(self, price_df: pl.DataFrame) -> pl.DataFrame:
        """Compute market-cap data from price/volume/turnover.

        Derives circulating shares from turnover rate:

            circulating_shares = volume / (turnover_rate / 100)

        then:

            circulating_market_cap = close * circulating_shares
            total_market_cap       = circulating_market_cap  (proxied)

        Shares are forward-filled within each stock on non-trading days.
        """
        schema = {
            "date": pl.Utf8,
            "code": pl.Utf8,
            "circulating_market_cap": pl.Float64,
            "total_market_cap": pl.Float64,
        }
        if len(price_df) == 0:
            return pl.DataFrame(schema=schema)

        return (
            price_df
            # Estimate circulating shares from turnover rate
            .with_columns(
                pl.when(
                    (pl.col("volume") > 0) & (pl.col("turn") > 0)
                )
                .then(pl.col("volume") / (pl.col("turn") / 100.0))
                .otherwise(None)
                .alias("_circ_shares")
            )
            # Forward-fill within each stock
            .with_columns(
                pl.col("_circ_shares")
                .forward_fill()
                .over("code")
                .alias("_circ_shares_ff")
            )
            # Fallback: if no turnover data at all, use volume as proxy
            .with_columns(
                pl.col("_circ_shares_ff")
                .fill_null(pl.col("volume"))
                .alias("_circ_shares_final")
            )
            # Compute market caps
            .with_columns(
                (pl.col("close") * pl.col("_circ_shares_final"))
                .alias("circulating_market_cap"),
            )
            .with_columns(
                pl.col("circulating_market_cap").alias("total_market_cap"),
            )
            .select("date", "code", "circulating_market_cap", "total_market_cap")
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save_parquet(
        self,
        price_df: pl.DataFrame,
        fundamental_df: pl.DataFrame,
        industry_df: pl.DataFrame,
        end_date: str,
    ) -> None:
        """Write DataFrames to compressed Parquet files under ``data/raw/``."""
        raw_dir = os.path.join(self._project_root, "data", "raw")
        os.makedirs(raw_dir, exist_ok=True)

        if len(price_df) > 0:
            price_df.write_parquet(
                os.path.join(raw_dir, f"price_{end_date}.parquet"),
                compression="zstd",
            )
        if len(fundamental_df) > 0:
            fundamental_df.write_parquet(
                os.path.join(raw_dir, f"fundamental_{end_date}.parquet"),
                compression="zstd",
            )
        if len(industry_df) > 0:
            industry_df.write_parquet(
                os.path.join(raw_dir, f"industry_{end_date}.parquet"),
                compression="zstd",
            )
