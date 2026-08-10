"""Point-in-time factor-exposure archive and quality metadata."""
from __future__ import annotations

import json
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from covariance_engine.errors import RiskModelInputError


FACTOR_COUNT = 42
SCHEMA_VERSION = 2
MODEL_VERSION = "2026.08.10.2"
_REFERENCE_INPUTS = ("industry_df", "fundamental_history", "total_shares")


def _frame_fingerprint(frame: pl.DataFrame) -> str:
    """Return an order-independent digest for a reference input frame."""
    columns = sorted(frame.columns)
    rows = [
        json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
        for row in frame.select(columns).iter_rows(named=True)
    ]
    payload = json.dumps({
        "schema": [(name, str(frame.schema[name])) for name in columns],
        "rows": sorted(rows),
    }, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _expected_manifest(inputs: dict[str, Any]) -> dict[str, Any]:
    from covariance_engine.pipeline import FACTOR_NAMES

    fingerprints = {
        name: _frame_fingerprint(inputs[name])
        for name in _REFERENCE_INPUTS
        if isinstance(inputs.get(name), pl.DataFrame)
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "data_mode": inputs.get("data_mode", "strict"),
        "factor_count": FACTOR_COUNT,
        "factor_names": FACTOR_NAMES,
        "input_fingerprints": fingerprints,
    }


def _manifest_matches(root: Path, expected: dict[str, Any]) -> bool:
    path = root / "manifest.json"
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")) == expected
    except (OSError, json.JSONDecodeError):
        return False


def _write_manifest(root: Path, manifest: dict[str, Any]) -> None:
    path = root / "manifest.json"
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def resolve_archive_root(
    archive_root: str | Path, inputs: dict[str, Any],
) -> Path:
    """Select an immutable namespace for the model and reference inputs."""
    manifest = _expected_manifest(inputs)
    identity = hashlib.sha256(json.dumps(
        manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")).hexdigest()[:16]
    return Path(archive_root) / f"v{SCHEMA_VERSION}_{identity}"


@dataclass(frozen=True)
class ExposureDay:
    X: np.ndarray
    codes: list[str]
    market_cap: np.ndarray
    growth_source: np.ndarray
    liquidity_source: np.ndarray
    quality: pl.DataFrame


def filter_complete_exposure_rows(
    day: ExposureDay, exposure_date: str,
) -> ExposureDay:
    """Keep only stocks whose complete 42-factor row is estimable that day."""
    valid = np.all(np.isfinite(day.X), axis=1) & np.isfinite(day.market_cap)
    coverage = float(np.mean(valid)) if len(valid) else 0.0
    if not valid.any():
        raise RiskModelInputError(
            f"no complete exposure rows for {exposure_date}"
        )
    if coverage < 0.50:
        raise RiskModelInputError(
            f"complete exposure coverage is severe for {exposure_date}: "
            f"{coverage:.1%}"
        )
    universe_quality = pl.DataFrame({
        "date": [exposure_date], "factor": ["Universe"],
        "raw_coverage": [coverage], "imputation_rate": [1.0 - coverage],
        "status": [coverage_status(coverage)],
    })
    quality = pl.concat(
        [day.quality, universe_quality], how="diagonal_relaxed"
    ) if not day.quality.is_empty() else universe_quality
    return ExposureDay(
        X=day.X[valid],
        codes=np.asarray(day.codes, dtype=object)[valid].tolist(),
        market_cap=day.market_cap[valid],
        growth_source=day.growth_source[valid],
        liquidity_source=day.liquidity_source[valid],
        quality=quality,
    )


def fundamentals_asof(history: pl.DataFrame, exposure_date: str) -> pl.DataFrame:
    """Return only reports known on the exposure date."""
    return history.filter(pl.col("available_date") <= exposure_date).sort(
        ["code", "report_date"]
    )


def coverage_status(raw_coverage: float) -> str:
    if raw_coverage < 0.50:
        return "severe"
    if raw_coverage < 0.80:
        return "warning"
    return "ok"


def size_buckets(market_cap: np.ndarray, count: int = 5) -> np.ndarray:
    """Assign deterministic equal-count buckets, including duplicate caps."""
    caps = np.asarray(market_cap, dtype=float)
    result = np.full(caps.shape, -1, dtype=np.int16)
    valid = np.flatnonzero(np.isfinite(caps) & (caps > 0))
    if valid.size == 0:
        return result
    order = valid[np.argsort(caps[valid], kind="stable")]
    result[order] = np.minimum(
        np.arange(order.size) * count // order.size, count - 1
    )
    return result


def impute_factor(
    values: np.ndarray,
    industries: np.ndarray,
    buckets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill by industry-size, industry, size, then whole-market medians."""
    filled = np.asarray(values, dtype=float).copy()
    industries = np.asarray(industries, dtype=object)
    buckets = np.asarray(buckets)
    source = np.full(filled.shape, "raw", dtype=object)
    raw = np.isfinite(filled)
    if not raw.any():
        raise ValueError("factor has no raw observations and cannot be imputed")

    def fill_group(mask: np.ndarray, label: str) -> None:
        for i in np.flatnonzero(~np.isfinite(filled)):
            peers = mask(i) & raw
            if peers.any():
                filled[i] = float(np.median(filled[peers]))
                source[i] = label

    fill_group(
        lambda i: (industries == industries[i]) & (buckets == buckets[i]),
        "industry_size",
    )
    fill_group(lambda i: industries == industries[i], "industry")
    fill_group(lambda i: buckets == buckets[i], "size")
    market_median = float(np.median(filled[raw]))
    missing = ~np.isfinite(filled)
    filled[missing] = market_median
    source[missing] = "market"
    return filled, source


def _atomic_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    frame.write_parquet(temporary, compression="zstd")
    os.replace(temporary, path)


def save_daily_exposure(
    archive_root: str | Path,
    exposure_date: str,
    codes: list[str],
    X: np.ndarray,
    market_cap: np.ndarray,
    quality: pl.DataFrame,
    growth_source: np.ndarray,
    liquidity_source: np.ndarray,
) -> Path:
    """Validate and atomically persist one daily exposure cross section."""
    root = Path(archive_root)
    X = np.asarray(X, dtype=float)
    market_cap = np.asarray(market_cap, dtype=float)
    if X.shape != (len(codes), FACTOR_COUNT):
        raise ValueError(f"expected {(len(codes), FACTOR_COUNT)} exposures, got {X.shape}")
    if not np.isfinite(X).all():
        bad = ~np.isfinite(X)
        columns = np.flatnonzero(np.any(bad, axis=0)).tolist()
        counts = {column: int(bad[:, column].sum()) for column in columns}
        raise ValueError(
            f"daily exposures for {exposure_date} contain non-finite values; "
            f"counts_by_column={counts}"
        )
    if len(set(codes)) != len(codes):
        raise ValueError("daily exposure codes must be unique")

    order = np.argsort(np.asarray(codes), kind="stable")
    sorted_codes = np.asarray(codes, dtype=object)[order]
    data: dict[str, Any] = {
        "date": [exposure_date] * len(codes),
        "code": sorted_codes,
        "market_cap": market_cap[order],
    }
    for index in range(FACTOR_COUNT):
        data[f"x_{index:02d}"] = X[order, index]
    data["growth_source"] = np.asarray(growth_source, dtype=object)[order]
    data["liquidity_source"] = np.asarray(liquidity_source, dtype=object)[order]
    target = root / f"exposures_{exposure_date}.parquet"
    _atomic_parquet(pl.DataFrame(data), target)

    if not quality.is_empty():
        quality = quality.with_columns(pl.lit(exposure_date).alias("date"))
        quality_path = root / "exposure_quality.parquet"
        prior = pl.read_parquet(quality_path) if quality_path.exists() else pl.DataFrame()
        combined = pl.concat([prior, quality], how="diagonal_relaxed")
        subset = [name for name in ("date", "factor") if name in combined.columns]
        if subset:
            combined = combined.unique(subset=subset, keep="last").sort(subset)
        _atomic_parquet(combined, quality_path)
    return target


def load_daily_exposure(
    archive_root: str | Path,
    exposure_date: str,
    codes: list[str] | None = None,
) -> ExposureDay:
    root = Path(archive_root)
    frame = pl.read_parquet(root / f"exposures_{exposure_date}.parquet")
    if codes is not None:
        index = {code: i for i, code in enumerate(frame["code"].to_list())}
        missing = [code for code in codes if code not in index]
        if missing:
            raise ValueError(f"archive is missing {len(missing)} requested codes")
        frame = frame[[index[code] for code in codes]]
    factor_columns = [f"x_{index:02d}" for index in range(FACTOR_COUNT)]
    quality_path = root / "exposure_quality.parquet"
    quality = pl.read_parquet(quality_path) if quality_path.exists() else pl.DataFrame()
    if not quality.is_empty() and "date" in quality.columns:
        quality = quality.filter(pl.col("date") == exposure_date)
    return ExposureDay(
        X=frame.select(factor_columns).to_numpy(),
        codes=frame["code"].to_list(),
        market_cap=frame["market_cap"].to_numpy(),
        growth_source=frame["growth_source"].to_numpy(),
        liquidity_source=frame["liquidity_source"].to_numpy(),
        quality=quality,
    )


def compute_one_date(exposure_date: str, **inputs: Any) -> ExposureDay:
    """Compute one archive date through the point-in-time exposure wrapper."""
    from covariance_engine.exposure import compute_exposures_with_quality

    day = compute_exposures_with_quality(exposure_date=exposure_date, **inputs)
    return filter_complete_exposure_rows(day, exposure_date)


def build_exposure_archive(
    dates: list[str],
    *,
    archive_root: str | Path,
    inputs: dict[str, Any],
) -> list[str]:
    """Compute only missing dates and leave incomplete temporary files alone."""
    batch_inputs = {
        "price_df", "fundamental_df", "industry_df", "fundamental_history",
        "total_shares", "market_returns",
    }
    if batch_inputs.issubset(inputs):
        return build_exposure_archive_batch(
            dates,
            archive_root=archive_root,
            data_mode=inputs.get("data_mode", "strict"),
            **{name: inputs[name] for name in batch_inputs},
        )

    root = Path(archive_root)
    root.mkdir(parents=True, exist_ok=True)
    expected_manifest = _expected_manifest(inputs)
    reusable = _manifest_matches(root, expected_manifest)
    completed: list[str] = []
    for exposure_date in sorted(set(dates)):
        target = root / f"exposures_{exposure_date}.parquet"
        if reusable and target.exists():
            continue
        day = compute_one_date(exposure_date, **inputs)
        save_daily_exposure(
            root, exposure_date, day.codes, day.X, day.market_cap,
            day.quality, day.growth_source, day.liquidity_source,
        )
        completed.append(exposure_date)

    _write_manifest(root, expected_manifest)
    return completed


def _aligned_panel(
    frame: pl.DataFrame,
    value: str,
    codes: list[str],
    dates: list[str],
) -> np.ndarray:
    pivot = frame.select("code", "date", value).pivot(
        index="code", on="date", values=value
    )
    available_dates = [date for date in dates if date in pivot.columns]
    result = np.full((len(codes), len(dates)), np.nan)
    if not available_dates:
        return result
    source_codes = pivot["code"].to_list()
    source = pivot.select(available_dates).to_numpy()
    target_rows = {code: index for index, code in enumerate(codes)}
    target_columns = {date: index for index, date in enumerate(dates)}
    columns = [target_columns[date] for date in available_dates]
    for row, code in enumerate(source_codes):
        target = target_rows.get(code)
        if target is not None:
            result[target, columns] = source[row]
    return result


def _growth_panel(
    history: pl.DataFrame,
    codes: list[str],
    dates: list[str],
) -> np.ndarray:
    result = np.full((len(codes), len(dates)), np.nan)
    records: dict[str, list[tuple[str, float, float]]] = {}
    for row in history.sort(["code", "available_date"]).iter_rows(named=True):
        revenue = np.nan if row["revenue"] is None else float(row["revenue"])
        net_income = (
            np.nan if row["net_income"] is None else float(row["net_income"])
        )
        records.setdefault(row["code"], []).append((
            row["available_date"], revenue, net_income
        ))
    x_centered = np.arange(5, dtype=float) - 2.0
    denominator = float(np.sum(x_centered ** 2))
    date_array = np.asarray(dates)
    for stock, code in enumerate(codes):
        rows = records.get(code, [])
        events = []
        for end in range(4, len(rows)):
            window = rows[end - 4:end + 1]
            revenue = np.asarray([row[1] for row in window])
            income = np.asarray([row[2] for row in window])
            if not (np.isfinite(revenue).all() and np.isfinite(income).all()):
                continue
            revenue_mean = np.mean(revenue)
            income_mean = np.mean(income)
            if abs(revenue_mean) <= 1e-12 or abs(income_mean) <= 1e-12:
                continue
            sgro = np.sum(x_centered * revenue) / denominator / revenue_mean
            egro = np.sum(x_centered * income) / denominator / income_mean
            events.append((
                window[-1][0], (0.47 / 0.71) * sgro + (0.24 / 0.71) * egro
            ))
        if not events:
            continue
        event_dates = np.asarray([event[0] for event in events])
        event_values = np.asarray([event[1] for event in events])
        positions = np.searchsorted(event_dates, date_array, side="right") - 1
        valid = positions >= 0
        result[stock, valid] = event_values[positions[valid]]
    return result


_FINANCIAL_FIELDS = (
    "equity", "net_income", "operating_cashflow", "total_assets",
    "total_liabilities", "long_term_debt",
)


def _fundamental_panels(
    history: pl.DataFrame,
    codes: list[str],
    dates: list[str],
) -> dict[str, np.ndarray]:
    """Build point-in-time financial panels using announcement dates."""
    panels = {
        field: np.full((len(codes), len(dates)), np.nan)
        for field in _FINANCIAL_FIELDS
    }
    if history.is_empty():
        return panels
    date_array = np.asarray(dates)
    by_code = history.sort(["code", "available_date"]).partition_by(
        "code", as_dict=True
    )
    for stock, code in enumerate(codes):
        frame = by_code.get((code,))
        if frame is None:
            continue
        event_dates = np.asarray(frame["available_date"].to_list())
        positions = np.searchsorted(event_dates, date_array, side="right") - 1
        valid = positions >= 0
        for field in _FINANCIAL_FIELDS:
            if field in frame.columns:
                values = frame[field].cast(pl.Float64).to_numpy()
                panels[field][stock, valid] = values[positions[valid]]
    return panels


def _share_panel(
    price_df: pl.DataFrame,
    codes: list[str],
    dates: list[str],
    dated_shares: pl.DataFrame | None = None,
    rolling_observations: int = 21,
) -> np.ndarray:
    """Estimate shares without using turnover or share evidence from the future."""
    volume = _aligned_panel(price_df, "volume", codes, dates)
    turnover = _aligned_panel(price_df, "turn", codes, dates)
    implied = np.divide(
        volume, turnover / 100.0, out=np.full_like(volume, np.nan),
        where=np.isfinite(volume) & np.isfinite(turnover) & (turnover > 0),
    )
    result = np.full_like(implied, np.nan)
    for stock in range(len(codes)):
        observations: list[float] = []
        for t, value in enumerate(implied[stock]):
            if np.isfinite(value) and value > 0:
                observations.append(float(value))
                observations = observations[-rolling_observations:]
            if observations:
                result[stock, t] = float(np.median(observations))
    if dated_shares is not None and "date" in dated_shares.columns:
        events = _aligned_panel(dated_shares, "total_shares", codes, dates)
        for stock in range(len(codes)):
            last = np.nan
            for t in range(len(dates)):
                if np.isfinite(events[stock, t]) and events[stock, t] > 0:
                    last = events[stock, t]
                if np.isfinite(last):
                    result[stock, t] = last
    return result


def _current_fundamental_arrays(
    fundamental_df: pl.DataFrame, codes: list[str],
) -> dict[str, np.ndarray]:
    names = {
        "equity": "股东权益",
        "income": "净利润",
        "cashflow": "经营活动现金流",
        "assets": "总资产",
        "liabilities": "总负债",
        "long_debt": "长期借款",
    }
    actual = names
    maps = {key: {} for key in names}
    for row in fundamental_df.iter_rows(named=True):
        for key, column in actual.items():
            maps[key][row["code"]] = row.get(column, np.nan)
    return {
        key: np.asarray([maps[key].get(code, np.nan) for code in codes], dtype=float)
        for key in maps
    }


def build_exposure_archive_batch(
    dates_to_build: list[str],
    *,
    archive_root: str | Path,
    price_df: pl.DataFrame,
    fundamental_df: pl.DataFrame,
    industry_df: pl.DataFrame,
    fundamental_history: pl.DataFrame,
    total_shares: pl.DataFrame,
    market_returns: pl.DataFrame,
    data_mode: str = "strict",
) -> list[str]:
    """Build all daily exposures from one set of rolling descriptor panels."""
    from covariance_engine.exposure import (
        _amihud_liquidity_batch_point_in_time,
        _beta_batch, _cmra_batch_point_in_time, _dastd_batch, _hsigma_batch,
        _liquidity_batch_point_in_time, _pivot_market_returns, _pivot_returns,
        _rstr_batch, finalize_style_exposures, orthogonalize,
    )
    from covariance_engine.pipeline import FACTOR_NAMES

    root = Path(archive_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_inputs = {
        "industry_df": industry_df,
        "fundamental_history": fundamental_history,
        "total_shares": total_shares,
        "data_mode": data_mode,
    }
    expected_manifest = _expected_manifest(manifest_inputs)
    reusable = _manifest_matches(root, expected_manifest)
    missing_dates = [
        date for date in sorted(set(dates_to_build))
        if not reusable or not (root / f"exposures_{date}.parquet").exists()
    ]
    if not missing_dates:
        return []

    returns, codes, dates = _pivot_returns(price_df)
    market = _pivot_market_returns(market_returns, dates)
    month_keys = [(int(date[:4]), int(date[5:7])) for date in dates]
    unique_months = sorted(set(month_keys))
    month_map = {month: index for index, month in enumerate(unique_months)}
    month_index = np.asarray([month_map[key] for key in month_keys], dtype=np.int32)
    beta = _beta_batch(returns, market, 252, 63)
    momentum = _rstr_batch(np.log1p(returns), 525, 21, 126)
    dastd = _dastd_batch(returns, 252, 42)
    hsigma = _hsigma_batch(returns, market, 252, 63)
    cmra = _cmra_batch_point_in_time(returns, month_index, 12)
    if data_mode == "proxy":
        market_caps = _aligned_panel(
            price_df, "total_market_cap", codes, dates
        )
        amounts = _aligned_panel(price_df, "amount", codes, dates)
        liquidity = _amihud_liquidity_batch_point_in_time(
            returns, amounts
        )
        raw_liquidity_source = "amihud_amount_proxy"
    elif data_mode == "strict":
        shares = _share_panel(price_df, codes, dates, total_shares)
        close = _aligned_panel(price_df, "close", codes, dates)
        market_caps = close * shares
        volume = _aligned_panel(price_df, "volume", codes, dates)
        turnover = np.divide(
            volume, shares, out=np.full_like(volume, np.nan),
            where=np.isfinite(shares) & (shares > 0),
        )
        liquidity = _liquidity_batch_point_in_time(turnover, month_index)
        raw_liquidity_source = "reported_turnover"
    else:
        raise ValueError(f"unsupported data mode: {data_mode}")
    growth = _growth_panel(fundamental_history, codes, dates)
    fundamentals = _fundamental_panels(fundamental_history, codes, dates)

    from covariance_engine.pipeline import INDUSTRY_FACTOR_NAMES
    industries = list(INDUSTRY_FACTOR_NAMES)
    industry_map = dict(zip(
        industry_df["code"].to_list(), industry_df["industry"].to_list()
    ))
    industry_values = np.asarray(
        [industry_map.get(code, "UNKNOWN") for code in codes], dtype=object
    )
    from covariance_engine.exposure import build_industry_dummy_matrix
    dummies = build_industry_dummy_matrix(codes, industry_df)
    if 1 + len(industries) + 10 != FACTOR_COUNT:
        raise ValueError(f"archive requires 31 industries, found {len(industries)}")

    date_index = {date: index for index, date in enumerate(dates)}
    completed, quality_frames = [], []
    for sequence, exposure_date in enumerate(missing_dates, start=1):
        t = date_index[exposure_date]
        caps = market_caps[:, t]
        size = np.log(np.maximum(caps, 1.0))

        def zscore(values: np.ndarray) -> np.ndarray:
            valid = np.isfinite(values)
            output = np.full_like(values, np.nan)
            if valid.sum() >= 2:
                scale = np.std(values[valid])
                output[valid] = (
                    (values[valid] - np.mean(values[valid])) / scale
                    if scale > 1e-12 else 0.0
                )
            return output

        resvol = (
            0.74 * zscore(dastd[:, t])
            + 0.16 * zscore(cmra[:, t])
            + 0.10 * zscore(hsigma[:, t])
        )
        valid_caps = np.isfinite(caps) & (caps > 0)
        size_z = np.full(len(codes), np.nan)
        if valid_caps.sum() >= 2:
            mean = np.average(size[valid_caps], weights=caps[valid_caps])
            scale = np.std(size[valid_caps] - mean)
            if scale > 1e-12:
                size_z[valid_caps] = (size[valid_caps] - mean) / scale
        nlsize = size_z ** 3
        equity = fundamentals["equity"][:, t]
        income = fundamentals["net_income"][:, t]
        cashflow = fundamentals["operating_cashflow"][:, t]
        assets = fundamentals["total_assets"][:, t]
        liabilities = fundamentals["total_liabilities"][:, t]
        long_debt = fundamentals["long_term_debt"][:, t]
        debt = np.where(np.isfinite(long_debt), long_debt, 0.0)
        btop = np.divide(equity, caps, out=np.full(len(codes), np.nan), where=valid_caps)
        etop = np.divide(income, caps, out=np.full(len(codes), np.nan), where=valid_caps)
        cetop = np.divide(cashflow, caps, out=np.full(len(codes), np.nan), where=valid_caps)
        earnings_yield = np.where(
            np.isfinite(cetop) & np.isfinite(etop), 0.6 * cetop + 0.4 * etop,
            np.where(np.isfinite(etop), etop, cetop),
        )
        dtoa = np.divide(liabilities, assets, out=np.full(len(codes), np.nan), where=assets > 0)
        mlev = np.divide(caps + debt, caps, out=np.full(len(codes), np.nan), where=valid_caps)
        blev = np.divide(equity + debt, equity, out=np.full(len(codes), np.nan), where=equity > 0)
        leverage = 0.38 * mlev + 0.35 * dtoa + 0.27 * blev

        buckets = size_buckets(caps)
        growth_raw = growth[:, t]
        liquidity_raw = liquidity[:, t]
        growth_filled, growth_source = impute_factor(
            growth_raw, industry_values, buckets
        )
        liquidity_filled, liquidity_source = impute_factor(
            liquidity_raw, industry_values, buckets
        )
        growth_source[growth_source == "raw"] = "level_fallback"
        liquidity_source[liquidity_source == "raw"] = raw_liquidity_source
        style = np.column_stack([
            size, beta[:, t], momentum[:, t], resvol, nlsize, btop,
            earnings_yield, growth_filled, leverage, liquidity_filled,
        ])
        for column in range(style.shape[1]):
            valid = np.isfinite(style[:, column]) & valid_caps
            if valid.sum() < 2:
                continue
            mean = np.average(style[valid, column], weights=caps[valid])
            scale = np.std(style[valid, column] - mean)
            if scale > 1e-12:
                style[valid, column] = (style[valid, column] - mean) / scale
            style[~valid, column] = np.nan
        X = np.column_stack([np.ones(len(codes)), dummies, style])
        regression_weights = np.sqrt(np.where(valid_caps, caps, 0.0))
        X[:, 35] = orthogonalize(X[:, 35], X[:, [33, 32]], regression_weights)
        X[:, 36] = orthogonalize(X[:, 36], X[:, [32]], regression_weights)
        X[:, 41] = orthogonalize(X[:, 41], X[:, [32]], regression_weights)
        X = finalize_style_exposures(X, caps, first_style=32)
        quality = pl.DataFrame({
            "date": [exposure_date, exposure_date, exposure_date],
            "factor": ["Growth", "LiquidityProxy", "Industry"],
            "raw_coverage": [
                float(np.mean(np.isfinite(growth_raw))),
                float(np.mean(np.isfinite(liquidity_raw))),
                float(np.mean(industry_values != "UNKNOWN")),
            ],
        }).with_columns(
            (1.0 - pl.col("raw_coverage")).alias("imputation_rate"),
            pl.col("raw_coverage").map_elements(
                coverage_status, return_dtype=pl.Utf8
            ).alias("status"),
        ).with_columns(
            pl.when(pl.col("factor") == "Industry")
            .then(pl.lit("current_classification_proxy"))
            .otherwise(pl.col("status"))
            .alias("status")
        )
        day = filter_complete_exposure_rows(ExposureDay(
            X=X, codes=codes, market_cap=caps,
            growth_source=growth_source, liquidity_source=liquidity_source,
            quality=quality,
        ), exposure_date)
        save_daily_exposure(
            root, exposure_date, day.codes, day.X, day.market_cap,
            pl.DataFrame(), day.growth_source, day.liquidity_source,
        )
        quality_frames.append(day.quality)
        completed.append(exposure_date)
        if sequence % 20 == 0 or sequence == len(missing_dates):
            print(f"Exposure archive: {sequence}/{len(missing_dates)} dates")

    quality_path = root / "exposure_quality.parquet"
    prior = pl.read_parquet(quality_path) if quality_path.exists() else pl.DataFrame()
    quality = pl.concat([prior, *quality_frames], how="diagonal_relaxed").unique(
        subset=["date", "factor"], keep="last"
    ).sort(["date", "factor"])
    _atomic_parquet(quality, quality_path)
    _write_manifest(root, expected_manifest)
    return completed
