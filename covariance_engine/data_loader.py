# covariance_engine/data_loader.py
"""Module 1: Data loader — fetches price from Sina Finance, industry from AKShare.

Outputs three Polars DataFrames saved as Parquet files in data/raw/:
- price:      Daily OHLCV data with computed daily_return (Sina Finance via SOCKS5 proxy pool)
- fundamental: Market cap data (circulating and total, derived from price/volume)
- industry:    Stock-to-Shenwan-industry mapping (AKShare, 7-day cache)
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Optional

import polars as pl


def clean_suspend_returns(df: pl.DataFrame) -> pl.DataFrame:
    """Mark suspended-day returns as NaN (zero volume -> NaN return)."""
    return df.with_columns(
        pl.when(pl.col("volume") > 0)
        .then(pl.col("close") / pl.col("preclose") - 1.0)
        .otherwise(None)
        .alias("daily_return")
    )


def merge_incremental_prices(
    existing: pl.DataFrame, fetched: pl.DataFrame,
) -> pl.DataFrame:
    """Merge on (date, code), preserving validated cached overlap rows."""
    if fetched.is_empty():
        return existing.sort(["code", "date"])
    return (
        pl.concat([fetched, existing], how="diagonal_relaxed")
        .unique(subset=["date", "code"], keep="last")
        .sort(["code", "date"])
    )


class DataLoader:
    """Load price, fundamental, and industry data."""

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

        self._project_root = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..")
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def load_all(self, end_date: str) -> dict[str, pl.DataFrame]:
        """Load price, fundamental, and industry data.

        Stock universe comes from SW industry classification (AKShare, cached).
        Price data comes from Sina Finance via SOCKS5 proxy pool.

        Parameters
        ----------
        end_date : str
            End date in ``"YYYY-MM-DD"`` format.

        Returns
        -------
        dict[str, pl.DataFrame]
            Keys: ``"price"``, ``"fundamental"``, ``"industry"``.
        """
        # 1. Get stock universe from SW industry
        industry_all = self._load_industry()

        if len(industry_all) == 0:
            return {
                "price": pl.DataFrame(),
                "fundamental": pl.DataFrame(),
                "industry": pl.DataFrame(),
            }

        stock_codes = industry_all["code"].unique().to_list()

        # 2. Fetch K-line from Sina Finance
        scores_path = os.path.join(self._project_root, "scores.json")
        from covariance_engine.sina_loader import fetch_sina_klines

        raw_df = fetch_sina_klines(stock_codes, scores_path)

        # 3. Filter to date range, compute returns, filter min listed
        if len(raw_df) > 0:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            start_dt = end_dt - timedelta(days=self.history_days * 2)
            start_date = start_dt.strftime("%Y-%m-%d")
            price_df = raw_df.filter(
                (pl.col("date") >= start_date) & (pl.col("date") <= end_date)
            )
            price_df = clean_suspend_returns(price_df)
            price_df = self._finalize_price_returns(price_df)
            price_df = self._filter_min_listed(price_df)
        else:
            price_df = raw_df

        # 4. Filter industry to stocks with price data
        if len(price_df) > 0:
            valid_codes = price_df["code"].unique().to_list()
            industry_df = industry_all.filter(pl.col("code").is_in(valid_codes))
        else:
            industry_df = industry_all.clear()

        # 5. Fundamental (market cap) from price/volume
        fundamental_df = self._load_fundamental(price_df)

        # 6. Persist
        self._save_parquet(price_df, fundamental_df, industry_df, end_date)

        return {
            "price": price_df,
            "fundamental": fundamental_df,
            "industry": industry_df,
        }

    # ------------------------------------------------------------------
    # Incremental update
    # ------------------------------------------------------------------

    def update_price(
        self,
        end_date: str,
        *,
        base_date: Optional[str] = None,
    ) -> pl.DataFrame:
        """Incrementally update price data: fetch new dates only, append.

        Finds the latest existing price Parquet, fetches Sina K-line for all
        stocks, keeps only dates not already cached, appends, and saves.

        Parameters
        ----------
        end_date : str
            Target date in ``"YYYY-MM-DD"`` format.
        base_date : str or None
            Base Parquet date. If None, auto-discovers the latest
            ``price_*.parquet`` in ``data/raw/``.

        Returns
        -------
        pl.DataFrame
            Updated price DataFrame covering all dates.
        """
        raw_dir = os.path.join(self._project_root, "data", "raw")

        # Discover latest existing price file
        if base_date is None:
            candidates = sorted(
                f for f in os.listdir(raw_dir)
                if f.startswith("price_") and f.endswith(".parquet")
            )
            if not candidates:
                # No existing data — do a full load
                return self.load_all(end_date)["price"]
            base_date = candidates[-1].replace("price_", "").replace(".parquet", "")

        base_path = os.path.join(raw_dir, f"price_{base_date}.parquet")
        print(f"  Base price data: {base_path}")
        existing = pl.read_parquet(base_path)
        long_history_path = os.path.join(
            self._project_root, "data", "reference", "price_history.parquet"
        )
        has_long_history = os.path.exists(long_history_path)
        if has_long_history:
            from covariance_engine.history_loader import merge_price_history

            existing = merge_price_history(
                existing, pl.read_parquet(long_history_path)
            )
        existing_dates = set(existing["date"].unique().to_list())

        # If cached data already covers end_date, skip fetch
        max_cached = max(existing_dates)
        if max_cached >= end_date:
            print(f"  Cache covers up to {max_cached} >= {end_date}, skipping fetch")
            existing = self._filter_price_window(
                existing, end_date, preserve_long_history=has_long_history
            )
            existing = self._finalize_price_returns(existing)
            existing = self._filter_min_listed(existing)
            return existing

        # Probe one stock first — skip full fetch if market hasn't updated
        scores_path = os.path.join(self._project_root, "scores.json")
        from covariance_engine.sina_loader import fetch_sina_klines

        print(f"  Probing sh.600519 for new trade dates...")
        probe = fetch_sina_klines(["sh.600519"], scores_path)
        if len(probe) == 0:
            raise RuntimeError(
                "price update probe failed; cannot conclude that the cache is current"
            )
        if probe["date"].max() <= max_cached:
            print(f"  No new trading days since {max_cached}, skipping fetch")
            existing = self._filter_price_window(
                existing, end_date, preserve_long_history=has_long_history
            )
            existing = self._finalize_price_returns(existing)
            existing = self._filter_min_listed(existing)
            return existing

        # Fetch full universe from Sina
        industry_all = self._load_industry()
        codes = industry_all["code"].unique().to_list()

        raw_df = fetch_sina_klines(codes, scores_path)

        # Fill missing (date, code) pairs as well as append new dates.
        if len(raw_df) > 0:
            existing_keys = existing.select("date", "code")
            new_df = raw_df.join(
                existing_keys, on=["date", "code"], how="anti"
            )
            n_new_dates = new_df["date"].n_unique()
            n_new_rows = len(new_df)
            print(f"  {n_new_rows} new rows ({n_new_dates} new dates)")

            if n_new_rows == 0:
                print("  No new data to append")
                existing = self._filter_price_window(
                    existing, end_date, preserve_long_history=has_long_history
                )
                existing = self._finalize_price_returns(existing)
                existing = self._filter_min_listed(existing)
                return existing

            # Compute daily_return for new rows, concat
            new_df = clean_suspend_returns(new_df)
            updated = merge_incremental_prices(existing, new_df)
        else:
            raise RuntimeError("full-universe price update returned no rows")

        # Filter to date range and re-apply min_listed
        updated = self._filter_price_window(
            updated, end_date, preserve_long_history=has_long_history
        )
        updated = self._finalize_price_returns(updated)
        updated = self._filter_min_listed(updated)

        # Save updated price
        self._save_parquet(
            updated,
            pl.DataFrame(schema={"date": pl.Utf8, "code": pl.Utf8}),
            pl.DataFrame(schema={"code": pl.Utf8, "industry": pl.Utf8}),
            end_date,
        )
        print(f"  Saved price_{end_date}.parquet")

        return updated

    def _filter_price_window(
        self,
        frame: pl.DataFrame,
        end_date: str,
        *,
        preserve_long_history: bool,
    ) -> pl.DataFrame:
        """Apply the rolling window unless an explicit long-history cache exists."""
        if preserve_long_history:
            return frame.filter(pl.col("date") <= end_date)
        end_dt = datetime.strptime(end_date, "%Y-%m-%d")
        start_date = (end_dt - timedelta(days=self.history_days * 2)).strftime(
            "%Y-%m-%d"
        )
        return frame.filter(
            (pl.col("date") >= start_date) & (pl.col("date") <= end_date)
        )

    def _finalize_price_returns(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Enforce local return-data quality gates without network access."""
        from covariance_engine.return_quality import evaluate_return_quality

        config = self.config["return_quality"]
        metrics = evaluate_return_quality(
            frame,
            lookback_days=config["risk_lookback_days"],
            warning_ratio=config["valid_coverage_warning"],
            severe_ratio=config["valid_coverage_severe"],
            latest_row_ratio=config["latest_row_coverage_severe"],
            baseline_days=config["latest_row_baseline_days"],
        )
        print(
            "  Return quality: "
            f"minimum_coverage={metrics['minimum_valid_return_ratio']:.1%}, "
            f"latest_coverage={metrics['latest_row_coverage']:.1%}, "
            f"status={metrics['status']}"
        )
        return frame

    # ------------------------------------------------------------------
    # Data filtering
    # ------------------------------------------------------------------

    def _filter_min_listed(self, df: pl.DataFrame) -> pl.DataFrame:
        counts = df.group_by("code").agg(pl.len().alias("n_obs"))
        valid_codes = counts.filter(
            pl.col("n_obs") >= self.min_listed_days
        )["code"].to_list()
        return df.filter(pl.col("code").is_in(valid_codes))

    # ------------------------------------------------------------------
    # Industry loading (AKShare + 7-day Parquet cache)
    # ------------------------------------------------------------------

    def _load_industry(
        self, codes: Optional[list[str]] = None,
    ) -> pl.DataFrame:
        """Load SW industry classification. If codes is None, return all stocks.

        Uses 7-day Parquet cache; falls back to AKShare on cache miss.
        """
        cache_dir = os.path.join(self._project_root, "data", "reference")
        cache_path = os.path.join(cache_dir, "sw_industry.parquet")

        if os.path.exists(cache_path):
            mtime = datetime.fromtimestamp(os.path.getmtime(cache_path))
            if (datetime.now() - mtime).days < 7:
                industry_df = pl.read_parquet(cache_path)
                if codes is not None:
                    industry_df = industry_df.filter(pl.col("code").is_in(codes))
                return industry_df

        try:
            import akshare as ak

            sw_list = ak.sw_index_first_info()
            all_rows: list[dict[str, str]] = []

            for _, row in sw_list.iterrows():
                sw_code = str(row["行业代码"]).split(".")[0]
                name = str(row["行业名称"])
                try:
                    comp = ak.index_component_sw(symbol=sw_code)
                    for _, c in comp.iterrows():
                        stock_code = str(c["证券代码"])
                        all_rows.append({
                            "code": self._normalise_stock_code(stock_code),
                            "industry": name,
                        })
                except Exception:
                    continue

            industry_df = pl.DataFrame(
                all_rows,
                schema={"code": pl.Utf8, "industry": pl.Utf8},
            )

            os.makedirs(cache_dir, exist_ok=True)
            industry_df.write_parquet(cache_path, compression="zstd")

        except Exception:
            if os.path.exists(cache_path):
                industry_df = pl.read_parquet(cache_path)
            else:
                raise RuntimeError(
                    "Cannot load SW industry data: AKShare unavailable "
                    "and no cache found at " + cache_path
                )

        if codes is not None:
            industry_df = industry_df.filter(pl.col("code").is_in(codes))
        return industry_df

    @staticmethod
    def _normalise_stock_code(code: str) -> str:
        code = code.strip()
        if code.startswith("6"):
            return f"sh.{code}"
        if code.startswith(("0", "3")):
            return f"sz.{code}"
        if code.startswith(("4", "8")):
            return f"bj.{code}"
        return f"sz.{code}"

    # ------------------------------------------------------------------
    # Fundamental (market cap) derived from price/volume
    # ------------------------------------------------------------------

    def _load_fundamental(self, price_df: pl.DataFrame) -> pl.DataFrame:
        schema = {
            "date": pl.Utf8, "code": pl.Utf8,
            "circulating_market_cap": pl.Float64,
            "total_market_cap": pl.Float64,
        }
        if len(price_df) == 0:
            return pl.DataFrame(schema=schema)

        from covariance_engine.fundamental_loader import (
            build_market_cap_history,
            load_market_cap_snapshot,
        )

        snapshot = load_market_cap_snapshot(self._project_root)
        enriched = build_market_cap_history(price_df, snapshot)
        return enriched.select(
            "date",
            "code",
            pl.col("total_market_cap").alias("circulating_market_cap"),
            "total_market_cap",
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
