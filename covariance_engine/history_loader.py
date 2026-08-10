"""Resumable long-history price and fundamental data loaders."""
from __future__ import annotations

import argparse
import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl


FINANCIAL_HISTORY_SCHEMA = {
    "code": pl.Utf8,
    "report_date": pl.Utf8,
    "available_date": pl.Utf8,
    "year": pl.Int32,
    "revenue": pl.Float64,
    "net_income": pl.Float64,
    "eps": pl.Float64,
    "equity": pl.Float64,
    "operating_cashflow": pl.Float64,
    "total_assets": pl.Float64,
    "total_liabilities": pl.Float64,
    "long_term_debt": pl.Float64,
}


def _bare_code(code: str) -> str:
    value = str(code).replace("sh.", "").replace("sz.", "").replace("bj.", "")
    if value.startswith(("sh", "sz", "bj")) and value[2:].isdigit():
        value = value[2:]
    return value


def _prefixed_code(code: str) -> str:
    bare = _bare_code(code)
    if bare.startswith("6"):
        return f"sh.{bare}"
    if bare.startswith(("0", "3")):
        return f"sz.{bare}"
    return f"bj.{bare}"


def _safe_float(value) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if np.isfinite(result) else np.nan


def _atomic_write_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.write_parquet(temporary, compression="zstd")
    os.replace(temporary, path)


def merge_price_history(local: pl.DataFrame, remote: pl.DataFrame) -> pl.DataFrame:
    """Merge price histories while preferring validated local overlap rows."""
    if remote.is_empty():
        return local.sort(["code", "date"])
    if local.is_empty():
        return remote.sort(["code", "date"])
    keys = ["date", "code"]
    local_values = [name for name in local.columns if name not in keys]
    remote_values = [name for name in remote.columns if name not in keys]
    overlap = set(local_values) & set(remote_values)
    joined = local.join(
        remote, on=keys, how="full", coalesce=True, suffix="_remote"
    )
    joined = joined.with_columns([
        pl.coalesce(name, f"{name}_remote").alias(name)
        for name in overlap
    ]).drop([f"{name}_remote" for name in overlap])
    ordered = keys + local_values + [
        name for name in remote_values if name not in local_values
    ]
    return joined.select(ordered).sort(["code", "date"])


def parse_financial_abstract_history(code: str, raw) -> pl.DataFrame:
    """Parse annual AKShare financial-abstract columns without look-ahead."""
    rows: list[dict] = []
    if raw is None or len(raw) < 4:
        return pl.DataFrame(schema=FINANCIAL_HISTORY_SCHEMA)

    indicator_column = "指标" if "指标" in raw.columns else raw.columns[0]
    indicators = raw[indicator_column].astype(str)

    def value_for(column, names: tuple[str, ...], fallback_row: int) -> float:
        matches = raw.index[indicators.isin(names)].to_list()
        if not matches and fallback_row >= len(raw):
            return np.nan
        row_index = matches[0] if matches else fallback_row
        return _safe_float(raw.loc[row_index, column])

    for column in list(raw.columns)[2:]:
        raw_date = str(column)[:10]
        try:
            date_format = "%Y%m%d" if "-" not in raw_date else "%Y-%m-%d"
            parsed = datetime.strptime(raw_date, date_format).date()
        except ValueError:
            continue
        if parsed.month != 12 or parsed.day != 31:
            continue
        report_date = parsed.isoformat()
        rows.append({
            "code": _prefixed_code(code),
            "report_date": report_date,
            "available_date": date(parsed.year + 1, 5, 1).isoformat(),
            "year": parsed.year,
            "revenue": value_for(column, ("营业总收入", "营业收入", "Revenue"), 1),
            "net_income": value_for(column, ("归母净利润", "净利润", "Net Income"), 3),
            "eps": value_for(column, ("基本每股收益", "EPS"), 0),
            "equity": value_for(column, ("股东权益合计", "股东权益"), 5),
            "operating_cashflow": value_for(
                column, ("经营活动产生的现金流量净额", "经营活动现金流量净额"), 6
            ),
            "total_assets": value_for(column, ("资产总计", "总资产"), 7),
            "total_liabilities": value_for(column, ("负债合计", "总负债"), 8),
            "long_term_debt": value_for(column, ("长期借款",), 9),
        })

    if not rows:
        return pl.DataFrame(schema=FINANCIAL_HISTORY_SCHEMA)
    return pl.DataFrame(rows, schema=FINANCIAL_HISTORY_SCHEMA).sort("report_date")


def _fetch_financial_history_one(code: str) -> pl.DataFrame:
    import akshare as ak

    raw = ak.stock_financial_abstract(symbol=_bare_code(code))
    return parse_financial_abstract_history(code, raw)


def parse_income_statement_year(raw, year: int) -> pl.DataFrame:
    """Normalize one full-market annual income-statement response."""
    if raw is None or raw.empty:
        return pl.DataFrame(schema=FINANCIAL_HISTORY_SCHEMA)
    rows = []
    fallback_date = date(year + 1, 5, 1).isoformat()
    for _, item in raw.iterrows():
        announced = item.get("公告日期")
        announced_text = str(announced)[:10]
        try:
            datetime.strptime(announced_text, "%Y-%m-%d")
            available_date = announced_text
        except ValueError:
            available_date = fallback_date
        rows.append({
            "code": _prefixed_code(str(item.get("股票代码")).zfill(6)),
            "report_date": f"{year}-12-31",
            "available_date": available_date,
            "year": year,
            "revenue": _safe_float(item.get("营业总收入")),
            "net_income": _safe_float(item.get("净利润")),
            "eps": np.nan,
        })
    return pl.DataFrame(rows, schema=FINANCIAL_HISTORY_SCHEMA)


def _announcement_date(item, year: int) -> str:
    announced_text = str(item.get("公告日期"))[:10]
    try:
        datetime.strptime(announced_text, "%Y-%m-%d")
        return announced_text
    except ValueError:
        return date(year + 1, 5, 1).isoformat()


def parse_balance_sheet_year(raw, year: int) -> pl.DataFrame:
    """Normalize one full-market annual balance-sheet response."""
    if raw is None or raw.empty:
        return pl.DataFrame(schema=FINANCIAL_HISTORY_SCHEMA)
    rows = [{
        "code": _prefixed_code(str(item.get("股票代码")).zfill(6)),
        "report_date": f"{year}-12-31",
        "available_date": _announcement_date(item, year),
        "year": year,
        "equity": _safe_float(item.get("股东权益合计")),
        "total_assets": _safe_float(item.get("资产-总资产")),
        "total_liabilities": _safe_float(item.get("负债-总负债")),
        "long_term_debt": _safe_float(item.get("长期借款")),
    } for _, item in raw.iterrows()]
    return pl.DataFrame(rows, schema=FINANCIAL_HISTORY_SCHEMA)


def parse_cashflow_statement_year(raw, year: int) -> pl.DataFrame:
    """Normalize one full-market annual cash-flow response."""
    if raw is None or raw.empty:
        return pl.DataFrame(schema=FINANCIAL_HISTORY_SCHEMA)
    rows = [{
        "code": _prefixed_code(str(item.get("股票代码")).zfill(6)),
        "report_date": f"{year}-12-31",
        "available_date": _announcement_date(item, year),
        "year": year,
        "operating_cashflow": _safe_float(
            item.get("经营性现金流-现金流量净额")
        ),
    } for _, item in raw.iterrows()]
    return pl.DataFrame(rows, schema=FINANCIAL_HISTORY_SCHEMA)


def combine_financial_statement_frames(*frames: pl.DataFrame) -> pl.DataFrame:
    """Combine annual statements and use the latest required announcement date."""
    normalized = []
    for frame in frames:
        if frame is None or frame.is_empty():
            continue
        missing = [name for name in FINANCIAL_HISTORY_SCHEMA if name not in frame.columns]
        if missing:
            frame = frame.with_columns([
                pl.lit(None).cast(FINANCIAL_HISTORY_SCHEMA[name]).alias(name)
                for name in missing
            ])
        frame = frame.select(list(FINANCIAL_HISTORY_SCHEMA)).with_columns([
            pl.when(pl.col(name).is_finite()).then(pl.col(name)).otherwise(None).alias(name)
            for name, dtype in FINANCIAL_HISTORY_SCHEMA.items()
            if dtype in (pl.Float64, pl.Float32)
        ])
        normalized.append(frame)
    if not normalized:
        return pl.DataFrame(schema=FINANCIAL_HISTORY_SCHEMA)
    numeric = [
        name for name, dtype in FINANCIAL_HISTORY_SCHEMA.items()
        if dtype in (pl.Float64, pl.Float32)
    ]
    return (
        pl.concat(normalized, how="vertical_relaxed")
        .group_by(["code", "report_date", "year"])
        .agg(
            pl.col("available_date").max(),
            *[pl.col(name).drop_nulls().last().alias(name) for name in numeric],
        )
        .select(list(FINANCIAL_HISTORY_SCHEMA))
        .sort(["code", "report_date"])
    )


def ensure_historical_fundamental_cache(
    codes: list[str],
    project_root: str,
    workers: int = 5,
) -> pl.DataFrame:
    """Fetch annual full-market income statements and build a resumable cache."""
    reference = Path(project_root) / "data" / "reference"
    parts = reference / "fundamental_history_years"
    parts.mkdir(parents=True, exist_ok=True)
    balance_parts = reference / "fundamental_history_balance"
    cashflow_parts = reference / "fundamental_history_cashflow"
    balance_parts.mkdir(parents=True, exist_ok=True)
    cashflow_parts.mkdir(parents=True, exist_ok=True)

    import akshare as ak

    last_complete_year = datetime.now().year - 1
    years = list(range(2010, last_complete_year + 1))
    for completed_count, year in enumerate(years, start=1):
        target = parts / f"{year}.parquet"
        prior = pl.read_parquet(target) if target.exists() else pl.DataFrame()
        complete = (
            {"equity", "operating_cashflow", "total_assets", "total_liabilities"}
            .issubset(prior.columns)
            and prior.select(
                pl.col("equity").is_not_null().any()
                & pl.col("operating_cashflow").is_not_null().any()
            ).item()
        ) if not prior.is_empty() else False
        if complete:
            continue
        try:
            income = prior if not prior.is_empty() else parse_income_statement_year(
                ak.stock_lrb_em(date=f"{year}1231"), year
            )
            balance_path = balance_parts / f"{year}.parquet"
            if balance_path.exists():
                balance = pl.read_parquet(balance_path)
            else:
                balance = parse_balance_sheet_year(
                    ak.stock_zcfz_em(date=f"{year}1231"), year
                )
                _atomic_write_parquet(balance, balance_path)
            cashflow_path = cashflow_parts / f"{year}.parquet"
            if cashflow_path.exists():
                cashflow = pl.read_parquet(cashflow_path)
            else:
                cashflow = parse_cashflow_statement_year(
                    ak.stock_xjll_em(date=f"{year}1231"), year
                )
                _atomic_write_parquet(cashflow, cashflow_path)
            frame = combine_financial_statement_frames(
                income, balance, cashflow
            )
        except Exception as exc:
            print(f"Financial history {year}: {type(exc).__name__}")
            continue
        if not frame.is_empty():
            _atomic_write_parquet(frame, target)
        print(f"Financial history years: {completed_count}/{len(years)}")

    part_files = sorted(parts.glob("*.parquet"))
    if not part_files:
        cache = reference / "historical_fundamentals.parquet"
        if cache.exists():
            return pl.read_parquet(cache)
        return pl.DataFrame(schema=FINANCIAL_HISTORY_SCHEMA)

    combined = (
        pl.concat([pl.read_parquet(path) for path in part_files], how="diagonal_relaxed")
        .unique(subset=["code", "report_date"], keep="last")
        .sort(["code", "report_date"])
    )
    combined = combined.filter(pl.col("code").is_in(codes))
    _atomic_write_parquet(combined, reference / "historical_fundamentals.parquet")
    return combined


def _fetch_baostock_history(
    code: str,
    start_date: str,
    end_date: str,
) -> pl.DataFrame:
    import baostock as bs

    fields = "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg"
    query = bs.query_history_k_data_plus(
        _prefixed_code(code), fields,
        start_date=start_date, end_date=end_date,
        frequency="d", adjustflag="3",
    )
    rows = []
    while query.error_code == "0" and query.next():
        values = query.get_row_data()
        row = dict(zip(fields.split(","), values))
        rows.append({
            "date": row["date"],
            "code": _prefixed_code(row["code"]),
            "open": _safe_float(row["open"]),
            "high": _safe_float(row["high"]),
            "low": _safe_float(row["low"]),
            "close": _safe_float(row["close"]),
            "preclose": _safe_float(row["preclose"]),
            "volume": _safe_float(row["volume"]),
            "amount": _safe_float(row["amount"]),
            "turn": _safe_float(row["turn"]),
            "daily_return": _safe_float(row["pctChg"]) / 100.0,
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def _fetch_akshare_history(
    code: str,
    start_date: str,
    end_date: str,
) -> pl.DataFrame:
    """Fetch one stock from AKShare when BaoStock has no usable result."""
    import akshare as ak

    raw = ak.stock_zh_a_hist(
        symbol=_bare_code(code),
        period="daily",
        start_date=start_date.replace("-", ""),
        end_date=end_date.replace("-", ""),
        adjust="",
    )
    if raw is None or raw.empty:
        return pl.DataFrame()
    rows = []
    for _, row in raw.iterrows():
        pct_change = _safe_float(row.get("涨跌幅")) / 100.0
        close = _safe_float(row.get("收盘"))
        preclose = close / (1.0 + pct_change) if np.isfinite(pct_change) else np.nan
        rows.append({
            "date": str(row.get("日期"))[:10],
            "code": _prefixed_code(code),
            "open": _safe_float(row.get("开盘")),
            "high": _safe_float(row.get("最高")),
            "low": _safe_float(row.get("最低")),
            "close": close,
            "preclose": preclose,
            "volume": _safe_float(row.get("成交量")),
            "amount": _safe_float(row.get("成交额")),
            "turn": _safe_float(row.get("换手率")),
            "daily_return": pct_change,
        })
    return pl.DataFrame(rows)


def _parse_eastmoney_klines(code: str, payload: dict) -> pl.DataFrame:
    """Normalize EastMoney's compact kline response to the local schema."""
    rows = []
    data = payload.get("data") or {}
    for line in data.get("klines") or []:
        values = line.split(",")
        if len(values) < 11:
            continue
        close = _safe_float(values[2])
        pct_change = _safe_float(values[8]) / 100.0
        preclose = close / (1.0 + pct_change) if np.isfinite(pct_change) else np.nan
        rows.append({
            "date": values[0], "code": _prefixed_code(code),
            "open": _safe_float(values[1]), "high": _safe_float(values[3]),
            "low": _safe_float(values[4]), "close": close,
            "preclose": preclose, "volume": _safe_float(values[5]),
            "amount": _safe_float(values[6]), "turn": _safe_float(values[10]),
            "daily_return": pct_change,
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def _eastmoney_params(code: str, start_date: str, end_date: str) -> dict[str, str]:
    bare = _bare_code(code)
    market = "1" if bare.startswith("6") else "0"
    return {
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "ut": "7eea3edcaed734bea9cbfc24409ed989",
        "klt": "101", "fqt": "0", "secid": f"{market}.{bare}",
        "beg": start_date.replace("-", ""), "end": end_date.replace("-", ""),
    }


def _shard_needs_turnover(path: Path) -> bool:
    if not path.exists():
        return True
    try:
        frame = pl.read_parquet(path, columns=["turn"])
    except (OSError, pl.exceptions.ColumnNotFoundError):
        return True
    return frame.is_empty() or not frame["turn"].is_finite().any()


async def _backfill_price_history_with_proxies(
    codes: list[str], start_date: str, end_date: str, parts: Path,
    scores_path: str, concurrency: int = 12, request_interval: float = 0.25,
) -> None:
    """Bounded proxy-pool backfill; every proxy processes requests serially."""
    import aiohttp
    from aiohttp_socks import ProxyConnector
    from covariance_engine.sina_loader import load_proxies

    endpoint = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    markers = parts / "turnover_complete"
    markers.mkdir(exist_ok=True)
    candidates = load_proxies(scores_path)[:60]
    timeout = aiohttp.ClientTimeout(total=30, connect=10)

    async def healthy(proxy: str) -> str | None:
        connector = ProxyConnector.from_url(proxy)
        try:
            async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                async with session.get(
                    endpoint,
                    params=_eastmoney_params("sh.600519", "2026-07-01", "2026-07-02"),
                ) as response:
                    payload = await response.json(content_type=None)
                    return proxy if response.status == 200 and payload.get("data") else None
        except Exception:
            return None

    checked = await asyncio.gather(*(healthy(proxy) for proxy in candidates))
    proxies = [proxy for proxy in checked if proxy][:concurrency]
    if not proxies:
        raise RuntimeError("No proxy can reach the EastMoney history endpoint")
    print(f"EastMoney proxy pool: {len(proxies)} healthy workers")

    pending = [
        code for code in codes
        if not (markers / f"{_bare_code(code)}.ok").exists()
    ]
    queue: asyncio.Queue[tuple[str, int] | None] = asyncio.Queue()
    for code in pending:
        queue.put_nowait((code, 0))
    completed = 0
    failures: list[str] = []
    lock = asyncio.Lock()

    async def worker(proxy: str) -> None:
        nonlocal completed
        connector = ProxyConnector.from_url(proxy)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            while True:
                item = await queue.get()
                if item is None:
                    queue.task_done()
                    return
                code, attempt = item
                frame = pl.DataFrame()
                try:
                    async with session.get(
                        endpoint, params=_eastmoney_params(code, start_date, end_date),
                    ) as response:
                        if response.status == 200:
                            frame = _parse_eastmoney_klines(
                                code, await response.json(content_type=None)
                            )
                except Exception:
                    pass
                if not frame.is_empty():
                    _atomic_write_parquet(frame, parts / f"{_bare_code(code)}.parquet")
                    (markers / f"{_bare_code(code)}.ok").write_text(
                        "ok", encoding="ascii"
                    )
                    async with lock:
                        completed += 1
                        if completed % 100 == 0 or completed == len(pending):
                            print(f"Price history: {completed}/{len(pending)} saved")
                elif attempt < 2:
                    queue.put_nowait((code, attempt + 1))
                else:
                    failures.append(code)
                queue.task_done()
                await asyncio.sleep(request_interval)

    workers = [asyncio.create_task(worker(proxy)) for proxy in proxies]
    await queue.join()
    for _ in workers:
        queue.put_nowait(None)
    await asyncio.gather(*workers)
    if failures:
        (parts / "failures.txt").write_text("\n".join(sorted(failures)), encoding="utf-8")
        print(f"Price history failures after retries: {len(failures)}")


def fetch_price_history_one(
    code: str,
    start_date: str,
    end_date: str,
) -> pl.DataFrame:
    """Fetch one stock through AKShare/EastMoney.

    BaoStock is deliberately not an automatic fallback because its low daily
    request limit is unsuitable for a full-market historical backfill.
    """
    return _fetch_akshare_history(code, start_date, end_date)


def _backfill_price_history_direct(
    codes: list[str], start_date: str, end_date: str, parts: Path,
    workers: int, request_interval: float,
) -> None:
    """Low-concurrency direct AKShare backfill with resumable shards."""
    pending = [
        code for code in codes
        if _shard_needs_turnover(parts / f"{_bare_code(code)}.parquet")
    ]

    def fetch(code: str) -> tuple[str, pl.DataFrame]:
        for _ in range(3):
            try:
                frame = fetch_price_history_one(code, start_date, end_date)
                if not frame.is_empty():
                    return code, frame
            except Exception:
                pass
            time.sleep(request_interval)
        return code, pl.DataFrame()

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch, code): code for code in pending}
        for completed, future in enumerate(as_completed(futures), start=1):
            code, frame = future.result()
            if frame.is_empty():
                failures.append(code)
            else:
                _atomic_write_parquet(frame, parts / f"{_bare_code(code)}.parquet")
            if completed % 100 == 0 or completed == len(pending):
                print(
                    f"Price history: {completed}/{len(pending)} requests, "
                    f"{completed - len(failures)} saved"
                )
    if failures:
        (parts / "failures.txt").write_text("\n".join(sorted(failures)), encoding="utf-8")


def _backfill_price_history_sina(
    codes: list[str], start_date: str, end_date: str, parts: Path,
    scores_path: str, batch_size: int = 500,
) -> None:
    """Fetch Sina's full history in resumable batches through its proxy pool."""
    from covariance_engine.data_loader import clean_suspend_returns
    from covariance_engine.sina_loader import fetch_sina_klines

    pending = [
        code for code in codes
        if not (parts / f"{_bare_code(code)}.parquet").exists()
    ]
    saved = 0
    failures: list[str] = []
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        frame = fetch_sina_klines(batch, scores_path)
        if not frame.is_empty():
            frame = frame.filter(
                (pl.col("date") >= start_date) & (pl.col("date") <= end_date)
            )
            frame = clean_suspend_returns(frame)
        returned = set(frame["code"].unique().to_list()) if not frame.is_empty() else set()
        for code in batch:
            stock = frame.filter(pl.col("code") == code)
            if stock.is_empty():
                failures.append(code)
                continue
            _atomic_write_parquet(stock, parts / f"{_bare_code(code)}.parquet")
            saved += 1
        print(
            f"Sina history batches: {min(start + len(batch), len(pending))}/"
            f"{len(pending)} requested, {saved} saved"
        )
    if failures:
        (parts / "failures.txt").write_text("\n".join(sorted(failures)), encoding="utf-8")


def backfill_price_history(
    codes: list[str],
    start_date: str,
    end_date: str,
    project_root: str,
    request_interval: float = 0.25,
    concurrency: int = 15,
    use_proxy_pool: bool = True,
) -> pl.DataFrame:
    """Fetch prices with Sina, then repair missing turnover with EastMoney."""
    reference = Path(project_root) / "data" / "reference"
    parts = reference / "price_history_parts"
    parts.mkdir(parents=True, exist_ok=True)

    scores_path = str(Path(project_root) / "scores.json")
    if not Path(scores_path).exists():
        raise FileNotFoundError(f"Proxy score file not found: {scores_path}")
    _backfill_price_history_sina(
        codes, start_date, end_date, parts, scores_path,
    )
    cache_path = reference / "price_history.parquet"
    local = pl.read_parquet(cache_path) if cache_path.exists() else pl.DataFrame()
    if not local.is_empty() and "turn" in local.columns:
        codes_with_turnover = set(
            local.filter(pl.col("turn").is_finite())["code"].unique().to_list()
        )
        turnover_repairs = [code for code in codes if code not in codes_with_turnover]
    else:
        turnover_repairs = list(codes)
    print(f"Turnover repair universe: {len(turnover_repairs)}/{len(codes)} stocks")
    if use_proxy_pool:
        asyncio.run(_backfill_price_history_with_proxies(
            turnover_repairs, start_date, end_date, parts, scores_path,
            concurrency=min(concurrency, 12), request_interval=request_interval,
        ))
    else:
        _backfill_price_history_direct(
            codes, start_date, end_date, parts,
            workers=min(concurrency, 5), request_interval=request_interval,
        )

    part_files = sorted(parts.glob("*.parquet"))
    if not part_files:
        raise RuntimeError("No historical price shards are available")
    remote = pl.concat(
        [pl.read_parquet(path) for path in part_files], how="diagonal_relaxed",
    )
    combined = merge_price_history(local, remote)
    _atomic_write_parquet(combined, cache_path)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill CNE5D historical inputs")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", required=True)
    parser.add_argument("--codes-file")
    parser.add_argument("--prices", action="store_true")
    parser.add_argument("--fundamentals", action="store_true")
    args = parser.parse_args()
    if args.codes_file:
        codes = [
            line.strip() for line in Path(args.codes_file).read_text().splitlines()
            if line.strip()
        ]
    else:
        industry_path = Path(args.project_root) / "data" / "reference" / "sw_industry.parquet"
        codes = pl.read_parquet(industry_path)["code"].unique().sort().to_list()
    if args.prices:
        backfill_price_history(
            codes, args.start, args.end, args.project_root,
        )
    if args.fundamentals:
        ensure_historical_fundamental_cache(codes, args.project_root)


if __name__ == "__main__":
    main()
