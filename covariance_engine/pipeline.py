"""Full CNE5 covariance matrix pipeline — reusable entry point.

Usage::

    from covariance_engine.pipeline import compute_covariance
    Sigma, X, F, sigma, codes = compute_covariance("2026-07-25")
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta

import numpy as np
import polars as pl

FACTOR_NAMES = [
    "Country",
    "农林牧渔", "基础化工", "钢铁", "有色金属", "电子", "汽车", "家用电器",
    "食品饮料", "纺织服饰", "轻工制造", "医药生物", "公用事业", "交通运输",
    "房地产", "商贸零售", "社会服务", "综合", "建筑材料", "建筑装饰",
    "电力设备", "国防军工", "计算机", "传媒", "通信", "银行", "非银金融",
    "机械设备", "煤炭", "石油石化", "环保", "美容护理",
    "Size", "Beta", "Momentum", "ResVol", "NLSIZE",
    "BTOP", "EarnYield", "Growth", "Leverage", "LiquidityProxy",
]
INDUSTRY_FACTOR_NAMES = tuple(FACTOR_NAMES[1:32])


def select_exposure_window(
    dates: list[str],
    regression_days: int = 756,
    descriptor_lookback: int = 525,
) -> tuple[list[str], list[str]]:
    """Return the bounded descriptor-input and regression-date windows."""
    ordered = sorted(set(dates))
    if len(ordered) < descriptor_lookback:
        return ordered, []
    exposure_start = max(
        descriptor_lookback - 1,
        len(ordered) - (regression_days + 1),
    )
    input_start = exposure_start - (descriptor_lookback - 1)
    return ordered[input_start:], ordered[exposure_start:]


def compute_covariance(end_date: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Run the full six-module pipeline and return (Sigma, X, F, sigma, codes).

    Parameters
    ----------
    end_date : str
        Target date in ``"YYYY-MM-DD"`` format.

    Returns
    -------
    Sigma : (N, N) np.ndarray — PSD stock covariance matrix.
    X : (N, 42) np.ndarray — factor exposure matrix (row order matches codes).
    F : (42, 42) np.ndarray — factor covariance matrix.
    sigma : (N,) np.ndarray — specific risk vector.
    codes : list[str] — stock codes matching matrix rows/cols.
    """
    t0_total = time.perf_counter()

    def _t() -> str:
        """Elapsed time since pipeline start."""
        return f"{time.perf_counter() - t0_total:.0f}s"

    print(f"\n{'='*60}")
    print(f"  CNE5 Covariance Matrix — {end_date}")
    print(f"{'='*60}")

    # ==================================================================
    # Module 1 — Data loading
    # ==================================================================
    from covariance_engine.data_loader import DataLoader
    from covariance_engine.errors import (
        RiskModelInputError, RiskModelNumericalError,
    )
    from covariance_engine.fundamental_loader import (
        build_market_cap_history,
        build_point_in_time_market_cap_history,
        ensure_fundamental_cache,
        load_market_cap_snapshot,
    )
    from covariance_engine.history_loader import (
        ensure_historical_fundamental_cache,
    )

    print(f"\n  [1/6] Loading data...")
    t0 = time.perf_counter()

    loader = DataLoader()
    _project_root = loader._project_root
    data_mode = loader.config.get("data", {}).get("mode", "proxy")

    # Price — incremental (skip fetch if cached)
    price_df = loader.update_price(end_date)
    if len(price_df) == 0:
        raise ValueError(f"No price data for end_date={end_date}")
    dt_price = time.perf_counter() - t0
    print(f"         Price: {price_df['date'].n_unique()} trading days ({dt_price:.0f}s)")

    # Industry
    industry_all = loader._load_industry()
    valid_codes = set(price_df["code"].unique().to_list())
    industry_df = industry_all.filter(pl.col("code").is_in(valid_codes))
    stock_codes = sorted(valid_codes)
    n_ind = industry_df["industry"].n_unique()
    print(f"         Industry: {len(stock_codes)} stocks, {n_ind} SW sectors")
    ensure_historical_fundamental_cache(stock_codes, _project_root)

    # Fundamentals — smart cache with new-report detection
    ak_codes = [
        c.replace("sh.", "").replace("sz.", "").replace("bj.", "")
        for c in stock_codes
    ]
    fundamental_raw = ensure_fundamental_cache(ak_codes, _project_root)
    fundamental_raw = fundamental_raw.with_columns(
        pl.col("code").map_elements(
            lambda c: (
                c if c.startswith(("sh.", "sz.", "bj."))
                else f"sh.{c}" if c.startswith("6")
                else f"sz.{c}" if c.startswith(("0", "3"))
                else f"bj.{c}"
            ),
            return_dtype=pl.Utf8,
        )
    )

    # 总资产/总负债 from 资产负债率 (needed by Leverage factor)
    alr = fundamental_raw["资产负债率"].to_numpy() / 100.0
    eq = fundamental_raw["股东权益"].to_numpy()
    ta = np.where(alr < 1.0, eq / (1.0 - alr), np.nan)
    td = np.where(alr < 1.0, ta - eq, np.nan)
    fundamental_df = fundamental_raw.select(
        ["code", "股东权益", "净利润", "经营活动现金流"]
    ).with_columns(
        pl.Series("总资产", ta, dtype=pl.Float64),
        pl.Series("总负债", td, dtype=pl.Float64),
        pl.lit(np.nan).cast(pl.Float64).alias("长期借款"),
    )

    # Market cap uses turnover-implied shares and only dated snapshot evidence.
    price_sorted = price_df.sort(["code", "date"])
    market_cap_snapshot = load_market_cap_snapshot(_project_root)
    snapshot_path = os.path.join(
        _project_root, "data", "reference", "market_cap_snapshot.parquet"
    )
    snapshot_date = datetime.fromtimestamp(
        os.path.getmtime(snapshot_path)
    ).date().isoformat()
    total_shares = market_cap_snapshot.select(
        "code",
        pl.lit(snapshot_date).alias("date"),
        (pl.col("total_market_cap") / pl.col("close")).alias("total_shares"),
    )
    if data_mode == "proxy":
        price_sorted = build_market_cap_history(
            price_sorted, market_cap_snapshot
        )
    elif data_mode == "strict":
        price_sorted = build_point_in_time_market_cap_history(
            price_sorted, total_shares
        )
    else:
        raise RiskModelInputError(f"unsupported data mode: {data_mode}")
    fund_df = price_sorted.select("date", "code", "total_market_cap")
    price_sorted = price_sorted.with_columns(
        pl.col("total_market_cap").alias("总市值")
    )

    # Cap-weighted market return (same valid stock set in both sums).
    from covariance_engine.exposure import _compute_market_returns

    mkt_ret = _compute_market_returns(price_sorted)

    N = len(stock_codes)
    T = price_sorted["date"].n_unique()
    dt_m1 = time.perf_counter() - t0
    print(f"         → {N} stocks, {T} trading days ({dt_m1:.0f}s)")

    # ==================================================================
    # Module 2 — Factor exposures
    # ==================================================================
    from covariance_engine.exposure_history import (
        build_exposure_archive,
        load_daily_exposure,
        resolve_archive_root,
    )

    print(f"\n  [2/6] Computing factor exposures...")
    t0 = time.perf_counter()
    archive_base = os.path.join(_project_root, "data", "exposure_history")
    history_path = os.path.join(
        _project_root, "data", "reference", "historical_fundamentals.parquet"
    )
    exposure_input_dates, exposure_dates = select_exposure_window(
        price_sorted["date"].unique().to_list()
    )
    if not os.path.exists(history_path):
        raise RiskModelInputError(
            "historical fundamentals are required for production exposures"
        )
    if len(exposure_dates) < 2:
        raise RiskModelInputError(
            "insufficient price history for prior-day production exposures"
        )
    historical_fundamentals = pl.read_parquet(history_path)
    exposure_price = price_sorted.filter(
        pl.col("date").is_in(exposure_input_dates)
    )
    archive_inputs = {
        "price_df": exposure_price,
        "fundamental_df": fundamental_df,
        "industry_df": industry_df,
        "fundamental_history": historical_fundamentals,
        "total_shares": total_shares,
        "market_returns": mkt_ret,
        "data_mode": data_mode,
    }
    archive_root = resolve_archive_root(archive_base, archive_inputs)
    build_exposure_archive(
        exposure_dates,
        archive_root=archive_root,
        inputs=archive_inputs,
    )
    latest_exposure = load_daily_exposure(
        archive_root, exposure_dates[-1]
    )
    stock_codes = latest_exposure.codes
    N = len(stock_codes)
    X = latest_exposure.X
    dt = time.perf_counter() - t0

    nan_x = np.sum(np.isnan(X))
    if nan_x > 0:
        raise RiskModelInputError(
            f"production exposure matrix contains {nan_x} non-finite values"
        )
    print(f"         → ({X.shape[0]}, {X.shape[1]}) matrix ({dt:.0f}s)" +
          (f", filled {nan_x} NaN" if nan_x > 0 else ""))

    # ==================================================================
    # Module 3 — Factor returns (WLS)
    # ==================================================================
    from covariance_engine.factor_return import (
        regress_exposure_archive,
    )

    print(f"\n  [3/6] Estimating factor returns (daily WLS)...")
    t0 = time.perf_counter()

    dates_list = exposure_dates[1:]
    latest_date = price_sorted["date"].max()

    # Pivot returns to (T, N) in one shot — faster than per-date filter loop
    ret_pivot_df = (
        price_sorted
        .filter(pl.col("date").is_in(dates_list))
        .select(["date", "code", "daily_return"])
        .pivot(index="date", on="code", values="daily_return")
        .sort("date")
    )
    pivoted_codes = [c for c in ret_pivot_df.columns if c != "date"]
    regression_codes = sorted(pivoted_codes)
    # Retain historical names for unbiased daily factor cross sections.
    col_idx = {c: i for i, c in enumerate(pivoted_codes)}
    ret_pivot = np.full((len(dates_list), len(regression_codes)), np.nan)
    raw = ret_pivot_df.select(pivoted_codes).to_numpy()
    for j, code in enumerate(regression_codes):
        cj = col_idx.get(code)
        if cj is not None:
            ret_pivot[: len(raw), j] = raw[:, cj]
    regression_index = {
        code: index for index, code in enumerate(regression_codes)
    }
    current_specific_indices = [regression_index[code] for code in stock_codes]

    # Market cap at latest date (vectorised lookup, avoids per-stock filter)
    mcap_latest = fund_df.filter(pl.col("date") == latest_date)
    mcap_map = dict(zip(mcap_latest["code"].to_list(), mcap_latest["total_market_cap"].to_list()))
    mcap_arr = np.array([mcap_map.get(c, np.nan) for c in stock_codes], dtype=np.float64)
    if not np.isfinite(mcap_arr).all():
        raise RiskModelInputError("latest market cap is missing for production stocks")
    fac_ret, spec_ret = regress_exposure_archive(
        ret_pivot, dates_list, regression_codes, archive_root,
        industry_count=n_ind,
    )

    valid_mask = ~np.all(np.isnan(fac_ret), axis=1)
    fr_valid = fac_ret[valid_mask]
    sr_valid = spec_ret[valid_mask][:, current_specific_indices]
    dt = time.perf_counter() - t0
    print(f"         → {fr_valid.shape[0]}/{len(dates_list)} valid days ({dt:.0f}s)")

    if len(fr_valid) < 10:
        raise ValueError(f"Only {len(fr_valid)} valid days — need ≥10")

    # ==================================================================
    # Module 4 — Factor covariance (MC OBA)
    # ==================================================================
    from covariance_engine.factor_cov import compute_factor_covariance

    print(f"\n  [4/6] Computing factor covariance (MC OBA, 100 sims)...")
    t0 = time.perf_counter()
    F = compute_factor_covariance(fr_valid, oba_method="monte_carlo", verbose=True)
    dt = time.perf_counter() - t0

    eig_F = np.linalg.eigvalsh(F)
    factor_condition = eig_F[-1] / eig_F[0]
    if not np.isfinite(F).all() or eig_F[0] <= 0:
        raise RiskModelNumericalError(
            f"factor covariance is not positive definite: min_eigenvalue={eig_F[0]}"
        )
    if factor_condition > 1e6 * (1 + 1e-10):
        raise RiskModelNumericalError(
            f"factor covariance condition number {factor_condition:.3g} exceeds 1e6"
        )
    print(f"         → F{F.shape}, cond={eig_F[-1]/eig_F[0]:.0f}, "
          f"PSD ({dt:.0f}s)")

    # ==================================================================
    # Module 5 — Specific risk
    # ==================================================================
    from covariance_engine.specific_risk import compute_specific_risk

    print(f"\n  [5/6] Estimating specific risk...")
    t0 = time.perf_counter()

    specific_risk_config = loader.config["specific_risk"]
    sigma = compute_specific_risk(
        sr_valid,
        mcap_arr,
        vol_half_life=specific_risk_config["volatility_half_life"],
        nw_lags=specific_risk_config["nw_lags"],
        nw_half_life=specific_risk_config["nw_half_life"],
        bayesian_q=specific_risk_config["bayesian_shrinkage"],
        vra_half_life=specific_risk_config["vra_half_life"],
    )
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise RiskModelNumericalError(
            "specific risk contains non-finite or non-positive estimates"
        )
    dt = time.perf_counter() - t0
    print(f"         → mean={np.nanmean(sigma):.4%} daily ({dt:.0f}s)")

    # ==================================================================
    # Module 6 — Stock covariance synthesis
    # ==================================================================
    from covariance_engine.cov_engine import synthesize_stock_covariance

    print(f"\n  [6/6] Synthesizing stock covariance...")
    t0 = time.perf_counter()
    Sigma = synthesize_stock_covariance(X, F, sigma)
    dt = time.perf_counter() - t0

    # ---- verify --------------------------------------------------------
    eig_S = np.linalg.eigvalsh(Sigma)
    w = np.ones(N) / N
    port_var = w @ Sigma @ w
    sys_var = w @ X @ F @ X.T @ w
    spec_var = np.sum((w * sigma) ** 2)

    tolerance = 1e-12 * max(float(eig_S[-1]), 1.0)
    if eig_S[0] < -tolerance:
        raise RiskModelNumericalError(
            f"stock covariance is not PSD: min_eigenvalue={eig_S[0]}"
        )
    if not np.isclose(port_var, sys_var + spec_var, rtol=1e-10):
        raise RiskModelNumericalError("stock covariance decomposition failed")

    print(f"         → Σ{Sigma.shape}, cond={eig_S[-1]/eig_S[0]:.0f}, "
          f"PSD ({dt:.0f}s)")

    # ---- risk summary --------------------------------------------------
    print(f"\n  {'─'*56}")
    print(f"  Portfolio (equal-weight, {N} stocks):")
    print(f"    Daily vol:   {np.sqrt(port_var)*100:.2f}%")
    print(f"    Annual vol:  {np.sqrt(port_var*252)*100:.2f}%")
    print(f"    Factor share: {sys_var/port_var*100:.1f}%")
    print(f"    Specific:     {spec_var/port_var*100:.1f}%")
    print(f"  {'─'*56}")

    # ---- semi-volatility (half-variance) --------------------------------
    from covariance_engine.semi_vol import compute_semi_volatility

    print(f"\n         Computing semi-volatility (126-day half-variance)...")
    t0 = time.perf_counter()
    ret_last_126 = ret_pivot[-126:, current_specific_indices].T  # (N, 126)
    up_vol, down_vol = compute_semi_volatility(ret_last_126, stock_codes)
    dt = time.perf_counter() - t0
    print(f"         → up_vol mean={np.nanmean(up_vol):.4%}  "
          f"down_vol mean={np.nanmean(down_vol):.4%} ({dt:.0f}s)")

    # ---- auto-save outputs ---------------------------------------------
    output_root = os.path.join(_project_root, "data", "output")
    run_metadata = {
        "data_mode": data_mode,
        "market_cap_source": (
            "current_share_proxy" if data_mode == "proxy"
            else "point_in_time_shares"
        ),
        "liquidity_source": (
            "amihud_amount_proxy" if data_mode == "proxy"
            else "reported_turnover"
        ),
        "point_in_time_grade": (
            "partial" if data_mode == "proxy" else "strict"
        ),
    }
    save_outputs(
        end_date, Sigma, X, F, sigma, stock_codes, output_root,
        up_vol=up_vol, down_vol=down_vol, run_metadata=run_metadata,
    )

    t_total = time.perf_counter() - t0_total
    print(f"\n  PIPELINE COMPLETE — {t_total:.0f}s total\n")

    return Sigma, X, F, sigma, stock_codes


# ======================================================================
# Save / load helpers
# ======================================================================

_META_FILE = "metadata.json"


def save_outputs(date: str, Sigma, X, F, sigma, codes, output_root: str = "data/output",
                 up_vol=None, down_vol=None, *, run_metadata=None):
    """Save outputs — cleans old files first so only the latest result remains."""
    import json as _json
    from datetime import datetime as _dt

    os.makedirs(output_root, exist_ok=True)
    arrays = [
        ("exposures", X), ("factor_cov", F),
        ("specific_risk", sigma), ("stock_cov", Sigma),
        ("up_vol", up_vol), ("down_vol", down_vol),
    ]
    staged: list[tuple[str, str]] = []
    meta_temporary = os.path.join(output_root, _META_FILE + ".tmp")
    try:
        for name, arr in arrays:
            if arr is None:
                continue
            final = os.path.join(output_root, f"{name}_{date}.npy")
            temporary = final + ".tmp"
            with open(temporary, "wb") as handle:
                np.save(handle, arr)
            staged.append((temporary, final))

        codes_final = os.path.join(output_root, f"codes_{date}.txt")
        codes_temporary = codes_final + ".tmp"
        with open(codes_temporary, "w", encoding="utf-8") as handle:
            handle.write("\n".join(codes))
        staged.append((codes_temporary, codes_final))

        factors_final = os.path.join(output_root, f"factor_names_{date}.json")
        factors_temporary = factors_final + ".tmp"
        with open(factors_temporary, "w", encoding="utf-8") as handle:
            _json.dump(FACTOR_NAMES, handle, ensure_ascii=False)
        staged.append((factors_temporary, factors_final))

        meta = {
            "date": date, "n_stocks": len(codes),
            "updated_at": _dt.now().isoformat(timespec="seconds"),
        }
        meta.update(run_metadata or {})
        with open(meta_temporary, "w", encoding="utf-8") as handle:
            _json.dump(meta, handle, ensure_ascii=False)

        for temporary, final in staged:
            os.replace(temporary, final)
        os.replace(meta_temporary, os.path.join(output_root, _META_FILE))

        for name, arr in arrays:
            if arr is not None:
                path = os.path.join(output_root, f"{name}_{date}.npy")
                mb = os.path.getsize(path) / (1024 * 1024)
                print(
                    f"         {name}_{date}.npy  {str(arr.shape):>20s}  "
                    f"{mb:>8.1f} MB"
                )

        for legacy, content in (
            ("codes.txt", "\n".join(codes)),
            ("factor_names.json", _json.dumps(FACTOR_NAMES, ensure_ascii=False)),
        ):
            final = os.path.join(output_root, legacy)
            temporary = final + ".tmp"
            with open(temporary, "w", encoding="utf-8") as handle:
                handle.write(content)
            os.replace(temporary, final)

        current_suffixes = (f"_{date}.npy", f"_{date}.txt", f"_{date}.json")
        for filename in os.listdir(output_root):
            if filename in {_META_FILE, "codes.txt", "factor_names.json"}:
                continue
            if filename.endswith(".tmp") or filename.endswith(current_suffixes):
                continue
            if filename.endswith((".npy", ".txt", ".json")):
                os.remove(os.path.join(output_root, filename))
    finally:
        for temporary, _ in staged:
            if os.path.exists(temporary):
                os.remove(temporary)
        if os.path.exists(meta_temporary):
            os.remove(meta_temporary)


def get_latest(output_root: str | None = None) -> tuple | None:
    """Return (Sigma, X, F, sigma, codes, meta) from the latest run, or None.

    Does NOT re-run the pipeline — reads existing .npy/codes/metadata.

    Parameters
    ----------
    output_root : str or None
        Path to ``data/output/``.  Defaults to the package's bundled
        ``data/output/`` directory, so it works from any working directory.
    """
    import json as _json

    if output_root is None:
        output_root = os.path.join(os.path.dirname(__file__), "..", "data", "output")
    output_root = os.path.normpath(output_root)

    if not os.path.isdir(output_root):
        return None

    meta_path = os.path.join(output_root, _META_FILE)
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, encoding="utf-8") as f:
        meta = _json.load(f)
    date = meta["date"]

    def _load(name):
        return np.load(os.path.join(output_root, f"{name}_{date}.npy"))

    # Codes
    codes_path = os.path.join(output_root, f"codes_{date}.txt")
    if not os.path.exists(codes_path):
        codes_path = os.path.join(output_root, "codes.txt")
    codes = []
    if os.path.exists(codes_path):
        with open(codes_path, encoding="utf-8") as f:
            codes = [line.strip() for line in f if line.strip()]

    return _load("stock_cov"), _load("exposures"), _load("factor_cov"), _load("specific_risk"), codes, meta


def get_latest_semi_vol(output_root: str | None = None) -> tuple | None:
    """Return (up_vol, down_vol, codes, meta) from the latest run, or None.

    Auto-locates the package's ``data/output/`` directory when *output_root*
    is not given.
    """
    import json as _json

    if output_root is None:
        output_root = os.path.join(os.path.dirname(__file__), "..", "data", "output")
    output_root = os.path.normpath(output_root)

    if not os.path.isdir(output_root):
        return None

    meta_path = os.path.join(output_root, _META_FILE)
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, encoding="utf-8") as f:
        meta = _json.load(f)
    date = meta["date"]

    up_vol = np.load(os.path.join(output_root, f"up_vol_{date}.npy"))
    down_vol = np.load(os.path.join(output_root, f"down_vol_{date}.npy"))

    codes_path = os.path.join(output_root, f"codes_{date}.txt")
    if not os.path.exists(codes_path):
        codes_path = os.path.join(output_root, "codes.txt")
    codes = []
    if os.path.exists(codes_path):
        with open(codes_path, encoding="utf-8") as f:
            codes = [line.strip() for line in f if line.strip()]

    return up_vol, down_vol, codes, meta


def get_closing_prices(date: str | None = None) -> tuple[dict[str, float], str]:
    """Return ``({code: close_price}, actual_date)`` for the latest trading day.

    Reads from cached price Parquet — zero network cost.  When *date* is
    omitted or falls on a non-trading day, the nearest earlier trading day
    with data is used.

    Parameters
    ----------
    date : str or None
        Target date ``"YYYY-MM-DD"``.  ``None`` uses today.

    Returns
    -------
    prices : dict[str, float]
        ``{"sh.600519": 1850.00, ...}``
    actual_date : str
        The date that *prices* correspond to.
    """
    from datetime import date as _date

    data_root = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
    if not os.path.isdir(data_root):
        return {}, ""

    candidates = sorted(
        f for f in os.listdir(data_root)
        if f.startswith("price_") and f.endswith(".parquet")
    )
    if not candidates:
        return {}, ""

    price_df = pl.read_parquet(os.path.join(data_root, candidates[-1]))
    available = sorted(price_df["date"].unique().to_list())

    if date is None:
        date = _date.today().strftime("%Y-%m-%d")

    # Walk back from *date* to nearest available trading day
    from datetime import datetime, timedelta
    target = datetime.strptime(date, "%Y-%m-%d")
    for _ in range(14):  # max 2 weeks back
        ds = target.strftime("%Y-%m-%d")
        if ds in available:
            day = price_df.filter(pl.col("date") == ds)
            prices = dict(zip(day["code"].to_list(), day["close"].to_list()))
            return prices, ds
        target -= timedelta(days=1)

    return {}, ""
