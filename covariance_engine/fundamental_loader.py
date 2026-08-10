"""Real fundamental data loader via AKShare (East Money API).

Fetches financial abstracts for all A-share stocks concurrently,
extracting equity, net profit, revenue, operating cash flow, and
asset-liability ratio for CNE5 factor computation.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import akshare as ak
import numpy as np
import polars as pl

SCHEMA = {
    "code": pl.Utf8,
    "股东权益": pl.Float64,
    "净利润": pl.Float64,
    "营业总收入": pl.Float64,
    "经营活动现金流": pl.Float64,
    "资产负债率": pl.Float64,
}

MARKET_CAP_SCHEMA = {
    "code": pl.Utf8,
    "close": pl.Float64,
    "total_market_cap": pl.Float64,
}


def _fetch_one(ak_code: str) -> dict | None:
    """Fetch financial abstract for one stock, return dict or None."""
    try:
        df = ak.stock_financial_abstract(symbol=ak_code)
        latest_col = df.columns[2]  # first data column = most recent period
        return {
            "code": ak_code,
            "股东权益": _safe_float(df.iloc[5][latest_col]),
            "净利润": _safe_float(df.iloc[3][latest_col]),
            "营业总收入": _safe_float(df.iloc[1][latest_col]),
            "经营活动现金流": _safe_float(df.iloc[7][latest_col]),
            "资产负债率": _safe_float(df.iloc[16][latest_col]),
        }
    except Exception:
        return None


def _safe_float(val) -> float:
    try:
        return float(val) if val is not None else np.nan
    except (ValueError, TypeError):
        return np.nan


def _bare_code(code: str) -> str:
    """Return a six-digit A-share code regardless of exchange prefix."""
    value = str(code).replace("sh.", "").replace("sz.", "").replace("bj.", "")
    if value.startswith(("sh", "sz", "bj")) and value[2:].isdigit():
        value = value[2:]
    return value


def _prefixed_code(code: str) -> str:
    code = _bare_code(code)
    if code.startswith("6"):
        return f"sh.{code}"
    if code.startswith(("0", "3")):
        return f"sz.{code}"
    return f"bj.{code}"


def _sina_rows_to_market_cap_snapshot(rows: list[dict]) -> pl.DataFrame:
    """Convert Sina quote rows; ``mktcap`` is reported in CNY 10,000."""
    converted = []
    for row in rows:
        try:
            close = float(row["trade"])
            total_market_cap = float(row["mktcap"]) * 10_000.0
            if close <= 0 or total_market_cap <= 0:
                continue
            converted.append({
                "code": _prefixed_code(row.get("symbol", row.get("code", ""))),
                "close": close,
                "total_market_cap": total_market_cap,
            })
        except (KeyError, TypeError, ValueError):
            continue
    return pl.DataFrame(converted, schema=MARKET_CAP_SCHEMA)


def _fetch_sina_market_cap_snapshot() -> pl.DataFrame:
    """Fetch all-A-share market caps from Sina in parallel by page."""
    import math
    import re
    import requests
    from akshare.stock.stock_zh_a_sina import demjson

    count_url = (
        "http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        "Market_Center.getHQNodeStockCount?node=hs_a"
    )
    data_url = (
        "http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        "Market_Center.getHQNodeData"
    )
    count_response = requests.get(count_url, timeout=20)
    count_response.raise_for_status()
    total = int(re.findall(r"\d+", count_response.text)[0])
    n_pages = math.ceil(total / 80)

    def _page(page: int) -> tuple[int, list[dict]]:
        params = {
            "page": page, "num": 80, "sort": "symbol", "asc": 1,
            "node": "hs_a", "symbol": "", "_s_r_a": "page",
        }
        response = requests.get(data_url, params=params, timeout=20)
        response.raise_for_status()
        return page, demjson.decode(response.text)

    page_rows = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_page, page) for page in range(1, n_pages + 1)]
        for future in as_completed(futures):
            page_rows.append(future.result())

    rows = []
    for _, values in sorted(page_rows):
        rows.extend(values)
    snapshot = _sina_rows_to_market_cap_snapshot(rows)
    if snapshot.is_empty():
        raise ValueError("Sina returned no valid market-cap rows")
    return snapshot


def load_market_cap_snapshot(
    project_root: str,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Load a cached all-A-share market-cap snapshot or refresh via AKShare."""
    cache_dir = os.path.join(project_root, "data", "reference")
    cache_path = os.path.join(cache_dir, "market_cap_snapshot.parquet")

    if os.path.exists(cache_path) and not force_refresh:
        cache_date = datetime.fromtimestamp(os.path.getmtime(cache_path)).date()
        if cache_date == datetime.now().date():
            return pl.read_parquet(cache_path)

    try:
        raw = ak.stock_zh_a_spot_em()
        snapshot = pl.from_pandas(raw).select(
            pl.col("代码").cast(pl.Utf8).map_elements(
                _prefixed_code, return_dtype=pl.Utf8,
            ).alias("code"),
            pl.col("最新价").cast(pl.Float64, strict=False).alias("close"),
            pl.col("总市值").cast(pl.Float64, strict=False).alias("total_market_cap"),
        ).filter(
            (pl.col("close") > 0) & (pl.col("total_market_cap") > 0)
        )
        if snapshot.is_empty():
            raise ValueError("AKShare returned no valid market-cap rows")
    except Exception as eastmoney_exc:
        try:
            snapshot = _fetch_sina_market_cap_snapshot()
        except Exception as sina_exc:
            if os.path.exists(cache_path):
                return pl.read_parquet(cache_path)
            raise RuntimeError(
                "No reliable market-cap snapshot available"
            ) from sina_exc

    os.makedirs(cache_dir, exist_ok=True)
    snapshot.write_parquet(cache_path, compression="zstd")
    return snapshot


def build_market_cap_history(
    price_df: pl.DataFrame,
    snapshot: pl.DataFrame,
) -> pl.DataFrame:
    """Attach historical market cap using stable shares from one snapshot."""
    valid_snapshot = snapshot.filter(
        (pl.col("close") > 0) & (pl.col("total_market_cap") > 0)
    ).with_columns(
        (pl.col("total_market_cap") / pl.col("close")).alias("_total_shares")
    ).select("code", "_total_shares", "total_market_cap")
    if valid_snapshot.is_empty():
        raise ValueError("market-cap snapshot contains no valid rows")

    return (
        price_df.sort(["code", "date"])
        .join(valid_snapshot.select("code", "_total_shares"), on="code", how="left")
        .with_columns(
            (pl.col("close") * pl.col("_total_shares")).alias("total_market_cap")
        )
        .drop("_total_shares")
    )


def build_point_in_time_market_cap_history(
    price_df: pl.DataFrame,
    dated_shares: pl.DataFrame,
    rolling_window: int = 21,
) -> pl.DataFrame:
    """Attach market cap using only share evidence observable by each date."""
    required = {"code", "date", "total_shares"}
    if not required.issubset(dated_shares.columns):
        raise ValueError("dated_shares must contain code, date, total_shares")
    return (
        price_df.sort(["code", "date"])
        .with_columns(
            pl.when(pl.col("turn").is_finite() & (pl.col("turn") > 0))
            .then(pl.col("volume") / (pl.col("turn") / 100.0))
            .otherwise(None)
            .alias("_implied_shares")
        )
        .with_columns(
            pl.col("_implied_shares")
            .rolling_median(window_size=rolling_window, min_samples=1)
            .over("code")
            .alias("_rolling_shares")
        )
        .join(
            dated_shares.select(
                "code", "date",
                pl.col("total_shares").alias("_dated_shares"),
            ),
            on=["code", "date"], how="left",
        )
        .with_columns(
            pl.coalesce("_dated_shares", "_rolling_shares")
            .forward_fill().over("code")
            .alias("_shares_asof")
        )
        .with_columns(
            (pl.col("close") * pl.col("_shares_asof"))
            .alias("total_market_cap")
        )
        .drop(
            "_implied_shares", "_rolling_shares", "_dated_shares",
            "_shares_asof",
        )
    )


def load_fundamentals(
    codes: list[str],
    n_workers: int = 5,
    batch_size: int = 100,
) -> pl.DataFrame:
    """Fetch fundamentals for all codes, return Polars DataFrame.

    Parameters
    ----------
    codes : list[str]
        Stock codes in akshare format (600519, 000001, etc.).
    n_workers : int
        Concurrent HTTP threads.  East Money API rate-limits at ~2-3
        effective concurrent requests, so >5 workers adds overhead
        without improving throughput.
    batch_size : int
        Progress report interval.

    Returns
    -------
    pl.DataFrame
        Schema: code, 股东权益, 净利润, 营业总收入, 经营活动现金流, 资产负债率.
    """
    t0 = time.perf_counter()
    print(f"Fetching fundamentals for {len(codes)} stocks "
          f"({n_workers} workers)...")

    results = []
    done = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_fetch_one, c): c for c in codes}
        for f in as_completed(futs):
            r = f.result()
            if r is not None:
                results.append(r)
            else:
                failed += 1
            done += 1
            if done % batch_size == 0:
                elapsed = time.perf_counter() - t0
                pct = done / len(codes) * 100
                eta = elapsed / done * (len(codes) - done) / 60
                print(f"  {done}/{len(codes)} ({pct:.0f}%)  "
                      f"{len(results)} success  ETA {eta:.1f}min")

    dt = time.perf_counter() - t0
    print(f"  {len(results)} success, {failed} failed ({dt:.1f}s)")

    if not results:
        return pl.DataFrame(schema=SCHEMA)

    return pl.DataFrame(results, schema=SCHEMA)


def ensure_fundamental_cache(
    codes: list[str],
    project_root: str,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Load fundamentals from cache or fetch from AKShare.

    Checks both cache age (30 days) AND whether AKShare has a newer reporting
    period than what's cached.  Probes one stock ("600519") to detect reporting
    period changes — this adds ~2 s but avoids unnecessary 55-min re-fetches.
    """
    cache_dir = os.path.join(project_root, "data", "reference")
    cache_path = os.path.join(cache_dir, "fundamentals.parquet")

    need_refresh = force_refresh or not os.path.exists(cache_path)

    if not need_refresh:
        cache_age = (datetime.now() - datetime.fromtimestamp(
            os.path.getmtime(cache_path))).days
        if cache_age >= 30:
            need_refresh = True
            print("  Fundamental cache expired (>30d)")
        else:
            # Check if AKShare has a newer reporting period
            try:
                probe = ak.stock_financial_abstract(symbol="600519")
                latest_akshare = probe.columns[2]  # first data column
                cached = pl.read_parquet(cache_path)
                # Cached data was fetched at a specific time; compare
                # reporting periods by probing the equity value — if
                # akshare's latest equity differs from cached 600519
                # equity, a new report has been published
                cached_row = cached.filter(pl.col("code") == "sh.600519")
                if len(cached_row) > 0:
                    akshare_equity = float(probe.iloc[5][latest_akshare])
                    cached_equity = cached_row["股东权益"][0]
                    if (akshare_equity is not None
                            and np.isfinite(akshare_equity)
                            and abs(akshare_equity - cached_equity) > 0.01 * abs(cached_equity)):
                        need_refresh = True
                        print("  New financial report detected, refreshing")
            except Exception:
                pass  # probe failed, rely on age-based expiry

    if not need_refresh:
        cache_age = (datetime.now() - datetime.fromtimestamp(
            os.path.getmtime(cache_path))).days
        print(f"  Using cached fundamentals ({cache_age}d old)")
        df = pl.read_parquet(cache_path)
        requested = {_bare_code(code) for code in codes}
        return df.filter(
            pl.col("code").map_elements(
                lambda code: _bare_code(code) in requested,
                return_dtype=pl.Boolean,
            )
        )

    # Fetch
    df = load_fundamentals(codes)

    # Cache
    os.makedirs(cache_dir, exist_ok=True)
    df.write_parquet(cache_path, compression="zstd")
    print(f"  Cached to {cache_path}")

    return df
