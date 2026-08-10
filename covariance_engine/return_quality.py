"""Historical stock-return validation and correction helpers."""
from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

from covariance_engine.errors import RiskModelInputError


CORRECTION_SCHEMA = {
    "code": pl.Utf8,
    "date": pl.Utf8,
    "original_return": pl.Float64,
    "corrected_return": pl.Float64,
    "status": pl.Utf8,
    "source": pl.Utf8,
    "checked_at": pl.Utf8,
}


def _normalize_corrections(corrections: pl.DataFrame) -> pl.DataFrame:
    if corrections.is_empty():
        return pl.DataFrame(schema=CORRECTION_SCHEMA)
    normalized = corrections.select([
        pl.col(name).cast(dtype).alias(name)
        for name, dtype in CORRECTION_SCHEMA.items()
    ])
    return (
        normalized.with_columns(
            (pl.col("status") == "verified").cast(pl.Int8).alias("_priority")
        )
        .sort(["code", "date", "_priority", "checked_at"])
        .unique(subset=["code", "date"], keep="last", maintain_order=True)
        .drop("_priority")
        .sort(["code", "date"])
    )


def load_return_corrections(path: str | Path) -> pl.DataFrame:
    """Load the sparse correction audit, returning a typed empty cache."""
    target = Path(path)
    if not target.exists():
        return pl.DataFrame(schema=CORRECTION_SCHEMA)
    return _normalize_corrections(pl.read_parquet(target))


def save_return_corrections(
    path: str | Path,
    corrections: pl.DataFrame,
) -> None:
    """Atomically save a unique correction audit with verified rows winning."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    _normalize_corrections(corrections).write_parquet(
        temporary, compression="zstd",
    )
    os.replace(temporary, target)


def _parse_checked_at(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def pending_candidates(
    candidates: pl.DataFrame,
    corrections: pl.DataFrame,
    *,
    now: datetime | None = None,
    retry_days: int = 7,
) -> pl.DataFrame:
    """Return candidates not verified and not protected by unresolved TTL."""
    if candidates.is_empty():
        return candidates
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    cache = {
        (row["code"], row["date"]): (row["status"], row["checked_at"])
        for row in _normalize_corrections(corrections).iter_rows(named=True)
    }
    keep: list[bool] = []
    for row in candidates.iter_rows(named=True):
        cached = cache.get((row["code"], row["date"]))
        if cached is None:
            keep.append(True)
            continue
        status, checked_at = cached
        if status == "verified":
            keep.append(False)
            continue
        checked = _parse_checked_at(checked_at)
        keep.append(
            checked is None
            or current - checked >= timedelta(days=retry_days)
        )
    return candidates.filter(pl.Series("_pending", keep))


def resolve_candidates(
    candidates: pl.DataFrame,
    existing_corrections: pl.DataFrame,
    *,
    fetcher: Callable[[str, str, str], pl.DataFrame],
    now: datetime | None = None,
    retry_days: int = 7,
    max_workers: int = 2,
    max_attempts: int = 2,
    request_interval_seconds: float = 0.35,
    sleeper: Callable[[float], None] = time.sleep,
    verified_source: str = "akshare_eastmoney",
) -> pl.DataFrame:
    """Resolve pending candidates in one bounded request per stock and attempt."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    pending = pending_candidates(
        candidates, existing_corrections, now=current, retry_days=retry_days,
    )
    if pending.is_empty():
        return _normalize_corrections(existing_corrections)

    rows_by_code: dict[str, list[dict]] = {}
    for row in pending.select(
        "code", "date", "original_return",
    ).iter_rows(named=True):
        rows_by_code.setdefault(row["code"], []).append(row)

    def fetch_one(code: str, rows: list[dict]) -> list[dict]:
        start_date = min(row["date"] for row in rows)
        end_date = max(row["date"] for row in rows)
        response: pl.DataFrame | None = None
        for attempt in range(max_attempts):
            try:
                response = fetcher(code, start_date, end_date)
                break
            except Exception:
                if attempt + 1 < max_attempts:
                    sleeper(request_interval_seconds)
        if response is not None and request_interval_seconds > 0:
            sleeper(request_interval_seconds)
        values: dict[str, float] = {}
        if response is not None and not response.is_empty():
            for item in response.select(
                "date", "daily_return",
            ).iter_rows(named=True):
                value = item["daily_return"]
                if value is not None and np.isfinite(value):
                    values[str(item["date"])[:10]] = float(value)
        checked_at = current.isoformat()
        resolved: list[dict] = []
        for row in rows:
            corrected = values.get(row["date"])
            verified = corrected is not None
            resolved.append({
                "code": code,
                "date": row["date"],
                "original_return": float(row["original_return"]),
                "corrected_return": corrected,
                "status": "verified" if verified else "unresolved",
                "source": verified_source if verified else "unresolved",
                "checked_at": checked_at,
            })
        return resolved

    resolved_rows: list[dict] = []
    worker_count = max(1, min(max_workers, len(rows_by_code)))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = {
            pool.submit(fetch_one, code, rows): code
            for code, rows in rows_by_code.items()
        }
        for future in as_completed(futures):
            resolved_rows.extend(future.result())
    new_rows = pl.DataFrame(resolved_rows, schema=CORRECTION_SCHEMA)
    return _normalize_corrections(
        pl.concat([existing_corrections, new_rows], how="diagonal_relaxed")
    )


def resolve_candidates_with_checkpoints(
    candidates: pl.DataFrame,
    corrections_path: str | Path,
    *,
    fetcher: Callable[[str, str, str], pl.DataFrame],
    now: datetime,
    retry_days: int,
    max_workers: int,
    max_attempts: int,
    request_interval_seconds: float,
    batch_codes: int = 25,
    verified_source: str = "akshare_eastmoney",
) -> pl.DataFrame:
    """Resolve candidates in resumable batches with progress and ETA output."""
    corrections = load_return_corrections(corrections_path)
    pending = pending_candidates(
        candidates, corrections, now=now, retry_days=retry_days,
    )
    all_codes = sorted(candidates["code"].unique().to_list())
    pending_codes = sorted(pending["code"].unique().to_list())
    total_codes = len(all_codes)
    completed_codes = total_codes - len(pending_codes)
    if completed_codes:
        print(
            f"  Return verification: {completed_codes}/{total_codes} codes "
            "restored from checkpoint",
            flush=True,
        )
    started = time.monotonic()
    processed_this_run = 0
    for offset in range(0, len(pending_codes), batch_codes):
        codes = pending_codes[offset:offset + batch_codes]
        batch = pending.filter(pl.col("code").is_in(codes))
        corrections = resolve_candidates(
            batch,
            corrections,
            fetcher=fetcher,
            now=now,
            retry_days=retry_days,
            max_workers=max_workers,
            max_attempts=max_attempts,
            request_interval_seconds=request_interval_seconds,
            verified_source=verified_source,
        )
        save_return_corrections(corrections_path, corrections)
        processed_this_run += len(codes)
        completed = completed_codes + processed_this_run
        elapsed = time.monotonic() - started
        remaining = total_codes - completed
        eta_seconds = (
            elapsed / processed_this_run * remaining
            if processed_this_run and remaining else 0.0
        )
        print(
            f"  Return verification: {completed}/{total_codes} codes, "
            f"ETA {eta_seconds / 60.0:.1f} min",
            flush=True,
        )
    return corrections


def fetch_akshare_daily_returns(
    code: str,
    start_date: str,
    end_date: str,
) -> pl.DataFrame:
    """Fetch source-provided daily percentage returns for one stock range."""
    import akshare as ak

    raw = ak.stock_zh_a_hist(
        symbol=code.split(".")[-1],
        period="daily",
        start_date=start_date.replace("-", ""),
        end_date=end_date.replace("-", ""),
        adjust="",
    )
    empty = pl.DataFrame(schema={
        "date": pl.Utf8,
        "daily_return": pl.Float64,
    })
    if raw is None or raw.empty:
        return empty
    if "日期" not in raw.columns or "涨跌幅" not in raw.columns:
        raise ValueError("AKShare history response lacks 日期/涨跌幅")
    return pl.DataFrame({
        "date": raw["日期"].astype(str).str[:10].to_list(),
        "daily_return": (
            raw["涨跌幅"].astype(float).to_numpy(dtype=float) / 100.0
        ),
    }, schema={"date": pl.Utf8, "daily_return": pl.Float64})


def fetch_sina_adjusted_returns_from_cache(
    code: str,
    start_date: str,
    end_date: str,
    *,
    cache_dir: str | Path,
) -> pl.DataFrame:
    """Compute returns from a cached Sina qianfuquan close series."""
    path = Path(cache_dir) / f"{code.split('.')[-1]}.parquet"
    empty = pl.DataFrame(schema={
        "date": pl.Utf8,
        "daily_return": pl.Float64,
    })
    if not path.exists():
        return empty
    adjusted = (
        pl.read_parquet(path)
        .sort("date")
        .with_columns(
            (pl.col("adjusted_close") / pl.col("adjusted_close").shift(1) - 1.0)
            .alias("daily_return")
        )
        .filter(
            (pl.col("date") >= start_date)
            & (pl.col("date") <= end_date)
        )
        .select("date", "daily_return")
    )
    return adjusted.filter(pl.col("daily_return").is_finite())


def prepare_sina_adjusted_fetcher(
    candidates: pl.DataFrame,
    corrections_path: str | Path,
    config: dict,
    *,
    now: datetime | None = None,
) -> Callable[[str, str, str], pl.DataFrame]:
    """Checkpoint missing Sina adjusted histories and return a local reader."""
    from covariance_engine.sina_loader import fetch_sina_adjusted_closes

    audit_path = Path(corrections_path)
    existing = load_return_corrections(audit_path)
    pending = pending_candidates(
        candidates,
        existing,
        now=now,
        retry_days=config["unresolved_retry_days"],
    )
    cache_dir = audit_path.parent / "sina_adjusted_parts"
    if not pending.is_empty():
        project_root = audit_path.parent.parent.parent
        fetch_sina_adjusted_closes(
            pending["code"].unique().to_list(),
            str(project_root / "scores.json"),
            cache_dir,
            concurrency=config.get("sina_adjusted_concurrency", 15),
            min_proxies=config.get("sina_adjusted_min_proxies", 5),
        )

    def fetcher(code: str, start_date: str, end_date: str) -> pl.DataFrame:
        return fetch_sina_adjusted_returns_from_cache(
            code, start_date, end_date, cache_dir=cache_dir,
        )

    return fetcher


def evaluate_return_quality(
    prices: pl.DataFrame,
    *,
    lookback_days: int = 504,
    warning_ratio: float = 0.90,
    severe_ratio: float = 0.80,
    latest_row_ratio: float = 0.90,
    baseline_days: int = 20,
) -> dict[str, float | str]:
    """Evaluate return and latest-row coverage, failing on severe gaps."""
    if prices.is_empty():
        raise RiskModelInputError("return coverage unavailable for empty prices")
    dates = sorted(prices["date"].unique().to_list())
    selected_dates = dates[-lookback_days:]
    eligible = (
        pl.col("volume").is_finite()
        & (pl.col("volume") > 0)
        & pl.col("open").is_finite()
        & pl.col("close").is_finite()
    )
    coverage = (
        prices.filter(pl.col("date").is_in(selected_dates))
        .group_by("date")
        .agg(
            eligible.cast(pl.Int64).sum().alias("eligible"),
            (eligible & pl.col("daily_return").is_finite())
            .cast(pl.Int64)
            .sum()
            .alias("valid"),
        )
        .filter(pl.col("eligible") > 0)
        .with_columns(
            (pl.col("valid") / pl.col("eligible")).alias("ratio")
        )
        .sort("date")
    )
    if coverage.is_empty():
        minimum_ratio = 1.0
        minimum_date = dates[-1]
    else:
        minimum = coverage.sort("ratio").row(0, named=True)
        minimum_ratio = float(minimum["ratio"])
        minimum_date = minimum["date"]
    if minimum_ratio < severe_ratio:
        raise RiskModelInputError(
            f"return coverage is severe for {minimum_date}: "
            f"{minimum_ratio:.1%}"
        )

    counts = prices.group_by("date").len().sort("date")
    latest_count = int(counts["len"][-1])
    prior_counts = counts["len"].to_numpy()[-(baseline_days + 1):-1]
    if len(prior_counts) == 0:
        latest_coverage = 1.0
    else:
        baseline = float(np.median(prior_counts))
        latest_coverage = latest_count / baseline if baseline > 0 else 1.0
    if latest_coverage < latest_row_ratio:
        raise RiskModelInputError(
            "latest price row coverage is severe: "
            f"{latest_coverage:.1%}"
        )
    return {
        "status": "warning" if minimum_ratio < warning_ratio else "ok",
        "minimum_valid_return_ratio": minimum_ratio,
        "latest_row_coverage": float(latest_coverage),
    }


def sanitize_price_returns(
    prices: pl.DataFrame,
    *,
    corrections_path: str | Path,
    config: dict,
    fetcher: Callable[[str, str, str], pl.DataFrame] | None = None,
    now: datetime | None = None,
) -> tuple[pl.DataFrame, dict[str, float | int | str]]:
    """Detect, resolve, apply, audit, and quality-check stock returns."""
    candidates = detect_suspicious_returns(
        prices,
        min_prior_observations=config["min_prior_observations"],
        return_floor=config["suspicious_return_floor"],
        max_intraday_abs_return=config["max_intraday_abs_return"],
    )
    existing = load_return_corrections(corrections_path)
    pending = pending_candidates(
        candidates,
        existing,
        now=now,
        retry_days=config["unresolved_retry_days"],
    )
    if pending.is_empty():
        corrections = existing
    else:
        verified_source = "akshare_eastmoney"
        request_fetcher = fetcher
        max_workers = config["max_workers"]
        max_attempts = config["max_attempts"]
        request_interval = config["request_interval_seconds"]
        if request_fetcher is None:
            request_fetcher = prepare_sina_adjusted_fetcher(
                candidates, corrections_path, config, now=now,
            )
            verified_source = "sina_qianfuquan"
            max_workers = config.get("sina_adjusted_concurrency", 15)
            max_attempts = 1
            request_interval = 0.0
        corrections = resolve_candidates(
            candidates,
            existing,
            fetcher=request_fetcher,
            now=now,
            retry_days=config["unresolved_retry_days"],
            max_workers=max_workers,
            max_attempts=max_attempts,
            request_interval_seconds=request_interval,
            verified_source=verified_source,
        )
        save_return_corrections(corrections_path, corrections)
    corrected = apply_return_corrections(prices, corrections)
    quality = evaluate_return_quality(
        corrected,
        lookback_days=config["risk_lookback_days"],
        warning_ratio=config["valid_coverage_warning"],
        severe_ratio=config["valid_coverage_severe"],
        latest_row_ratio=config["latest_row_coverage_severe"],
        baseline_days=config["latest_row_baseline_days"],
    )
    candidate_keys = candidates.select("code", "date").unique()
    candidate_audit = candidate_keys.join(
        corrections.select("code", "date", "status"),
        on=["code", "date"],
        how="left",
    )
    return corrected, {
        "suspected": candidates.height,
        "cache_hits": candidates.height - pending.height,
        "verified": candidate_audit.filter(
            pl.col("status") == "verified"
        ).height,
        "unresolved": candidate_audit.filter(
            pl.col("status") == "unresolved"
        ).height,
        **quality,
    }


def _changed_return_rows(
    before: pl.DataFrame,
    after: pl.DataFrame,
) -> int:
    comparison = pl.DataFrame({
        "before_return": before["daily_return"],
        "after_return": after["daily_return"],
        "before_preclose": before["preclose"],
        "after_preclose": after["preclose"],
    })
    return int(comparison.select(
        (
            ~pl.col("before_return").eq_missing(pl.col("after_return"))
            | ~pl.col("before_preclose").eq_missing(pl.col("after_preclose"))
        ).sum()
    ).item())


def _write_parquet_atomic(path: Path, frame: pl.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.write_parquet(temporary, compression="zstd")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def repair_project_price_caches(
    project_root: Path,
    *,
    fetcher: Callable[[str, str, str], pl.DataFrame] | None = None,
    now: datetime | None = None,
) -> dict:
    """Back up and materialize sparse return corrections into price caches."""
    import yaml

    root = project_root.resolve()
    checked_at = now or datetime.now(timezone.utc)
    if checked_at.tzinfo is None:
        checked_at = checked_at.replace(tzinfo=timezone.utc)
    backup_root = (
        root / "data" / "_backups"
        / f"{checked_at.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}-return-quality"
    ).resolve()
    backup_root.mkdir(parents=True, exist_ok=False)

    history_path = root / "data" / "reference" / "price_history.parquet"
    raw_paths = sorted((root / "data" / "raw").glob("price_*.parquet"))
    corrections_path = (
        root / "data" / "reference" / "return_corrections.parquet"
    )
    config_path = root / "covariance_engine" / "config.yaml"
    manifest_paths = sorted(
        (root / "data" / "exposure_history").glob("*/manifest.json")
    )
    if not history_path.exists():
        raise FileNotFoundError(history_path)
    if not raw_paths:
        raise FileNotFoundError(root / "data" / "raw" / "price_*.parquet")

    sources = [history_path, *raw_paths, config_path, *manifest_paths]
    if corrections_path.exists():
        sources.append(corrections_path)
    for source in sources:
        if not source.exists():
            continue
        relative = source.resolve().relative_to(root)
        destination = (backup_root / relative).resolve()
        if not destination.is_relative_to(backup_root):
            raise ValueError(f"unsafe backup destination: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))[
        "return_quality"
    ]
    history_before = pl.read_parquet(history_path)
    candidates = detect_suspicious_returns(
        history_before,
        min_prior_observations=config["min_prior_observations"],
        return_floor=config["suspicious_return_floor"],
        max_intraday_abs_return=config["max_intraday_abs_return"],
    )
    corrections_before = load_return_corrections(corrections_path)
    pending_before = pending_candidates(
        candidates,
        corrections_before,
        now=checked_at,
        retry_days=config["unresolved_retry_days"],
    )
    verified_source = "akshare_eastmoney"
    request_fetcher = fetcher
    max_workers = config["max_workers"]
    max_attempts = config["max_attempts"]
    request_interval = config["request_interval_seconds"]
    if request_fetcher is None:
        request_fetcher = prepare_sina_adjusted_fetcher(
            candidates, corrections_path, config, now=checked_at,
        )
        verified_source = "sina_qianfuquan"
        max_workers = config.get("sina_adjusted_concurrency", 15)
        max_attempts = 1
        request_interval = 0.0
    corrections = resolve_candidates_with_checkpoints(
        candidates,
        corrections_path,
        fetcher=request_fetcher,
        now=checked_at,
        retry_days=config["unresolved_retry_days"],
        max_workers=max_workers,
        max_attempts=max_attempts,
        request_interval_seconds=request_interval,
        verified_source=verified_source,
    )
    history_after = apply_return_corrections(history_before, corrections)
    quality = evaluate_return_quality(
        history_after,
        lookback_days=config["risk_lookback_days"],
        warning_ratio=config["valid_coverage_warning"],
        severe_ratio=config["valid_coverage_severe"],
        latest_row_ratio=config["latest_row_coverage_severe"],
        baseline_days=config["latest_row_baseline_days"],
    )
    candidate_audit = candidates.select("code", "date").unique().join(
        corrections.select("code", "date", "status"),
        on=["code", "date"],
        how="left",
    )
    quality = {
        "suspected": candidates.height,
        "cache_hits": candidates.height - pending_before.height,
        "verified": candidate_audit.filter(
            pl.col("status") == "verified"
        ).height,
        "unresolved": candidate_audit.filter(
            pl.col("status") == "unresolved"
        ).height,
        **quality,
    }
    changed_rows = {
        history_path.relative_to(root).as_posix(): _changed_return_rows(
            history_before, history_after,
        ),
    }
    _write_parquet_atomic(history_path, history_after)

    for raw_path in raw_paths:
        before = pl.read_parquet(raw_path)
        after = apply_return_corrections(before, corrections)
        evaluate_return_quality(
            after,
            lookback_days=config["risk_lookback_days"],
            warning_ratio=config["valid_coverage_warning"],
            severe_ratio=config["valid_coverage_severe"],
            latest_row_ratio=config["latest_row_coverage_severe"],
            baseline_days=config["latest_row_baseline_days"],
        )
        changed_rows[raw_path.relative_to(root).as_posix()] = (
            _changed_return_rows(before, after)
        )
        _write_parquet_atomic(raw_path, after)

    return {
        "backup_path": str(backup_root),
        "changed_rows": changed_rows,
        "quality": quality,
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Back up and repair historical stock-return caches.",
    )
    parser.add_argument(
        "--project-root", default=str(Path(__file__).parents[1]),
    )
    args = parser.parse_args()
    metrics = repair_project_price_caches(Path(args.project_root))
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))
    return 0


def detect_suspicious_returns(
    prices: pl.DataFrame,
    *,
    min_prior_observations: int = 60,
    return_floor: float = -0.21,
    max_intraday_abs_return: float = 0.20,
) -> pl.DataFrame:
    """Return mature negative gaps that require external verification."""
    valid_return = (
        pl.col("daily_return").is_finite().fill_null(False).cast(pl.Int64)
    )
    ordered = (
        prices.sort(["code", "date"])
        .with_columns(valid_return.alias("_valid_return"))
        .with_columns(
            (
                pl.col("_valid_return").cum_sum().over("code")
                - pl.col("_valid_return")
            ).alias("_prior_valid")
        )
    )
    return (
        ordered.filter(
            (pl.col("_prior_valid") >= min_prior_observations)
            & (pl.col("daily_return") < return_floor)
            & pl.col("open").is_finite()
            & pl.col("close").is_finite()
            & pl.col("volume").is_finite()
            & (pl.col("volume") > 0)
            & (
                (pl.col("close") / pl.col("open") - 1.0).abs()
                <= max_intraday_abs_return
            )
        )
        .with_columns(pl.col("daily_return").alias("original_return"))
        .drop("_valid_return", "_prior_valid")
    )


def apply_return_corrections(
    prices: pl.DataFrame,
    corrections: pl.DataFrame,
) -> pl.DataFrame:
    """Apply verified returns and mask unresolved suspicious observations."""
    if corrections.is_empty():
        return prices
    audit = corrections.select(
        "code", "date", "corrected_return", "status",
    )
    joined = prices.with_row_index("_row_order").join(
        audit, on=["code", "date"], how="left",
    )
    verified = (
        (pl.col("status") == "verified")
        & pl.col("corrected_return").is_finite()
    )
    unresolved = pl.col("status") == "unresolved"
    return (
        joined.with_columns(
            pl.when(verified)
            .then(pl.col("corrected_return"))
            .when(unresolved)
            .then(None)
            .otherwise(pl.col("daily_return"))
            .cast(pl.Float64)
            .alias("daily_return"),
            pl.when(verified)
            .then(pl.col("close") / (1.0 + pl.col("corrected_return")))
            .otherwise(pl.col("preclose"))
            .alias("preclose"),
        )
        .sort("_row_order")
        .drop("_row_order", "corrected_return", "status")
    )


if __name__ == "__main__":
    raise SystemExit(main())
