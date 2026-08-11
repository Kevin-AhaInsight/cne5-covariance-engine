"""Strict point-in-time CNE5D covariance forecast evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CNE5D_BIAS_WINDOW = 12
CNE5D_SMOOTHING_WINDOW = 63
LONG_HORIZON_BIAS_WINDOW = 252
EXPOSURE_LOOKBACK = 525
RISK_LOOKBACK = 504
STRICT_HISTORY_DAYS = EXPOSURE_LOOKBACK + RISK_LOOKBACK + CNE5D_BIAS_WINDOW
STRICT_ARCHIVE_DAYS = RISK_LOOKBACK + CNE5D_BIAS_WINDOW + 1
OBA_METHODS = ("none", "eigenvalue_flooring", "monte_carlo")
DEFAULT_EVALUATION_MODE = "quick"
EVALUATION_MODES = {
    "quick": {"models": ("daily_exposure",), "stride": 20},
    "strict": {"models": ("daily_exposure",), "stride": 1},
    "compare": {
        "models": ("daily_exposure", "terminal_exposure"),
        "stride": 20,
    },
}


def weighted_mean_bias(bias: np.ndarray, market_caps: np.ndarray) -> float:
    mask = np.isfinite(bias) & np.isfinite(market_caps) & (market_caps > 0)
    if not mask.any():
        return float("nan")
    return float(np.average(bias[mask], weights=market_caps[mask]))


def compare_models(old_result: dict, new_result: dict) -> dict:
    for key in ("dates", "portfolio_ids"):
        if list(old_result.get(key, [])) != list(new_result.get(key, [])):
            raise ValueError(f"old and new model {key} do not match")
    return {"old": old_result, "new": new_result}


def has_strict_history(trading_days: int) -> bool:
    return trading_days >= STRICT_HISTORY_DAYS


def rolling_bias_stats(
    realized: np.ndarray,
    predicted: np.ndarray,
    window: int = CNE5D_BIAS_WINDOW,
) -> dict[str, np.ndarray | int]:
    """Compute rolling bias statistics from realized returns/predicted vol."""
    realized = np.asarray(realized, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if realized.ndim == 1:
        realized = realized[:, None]
        predicted = predicted[:, None]
    mean_b, p5_b, p95_b, mrad_b = [], [], [], []
    for start in range(realized.shape[0] - window + 1):
        biases = []
        for column in range(realized.shape[1]):
            r = realized[start:start + window, column]
            p = predicted[start:start + window, column]
            valid = np.isfinite(r) & np.isfinite(p) & (p > 0)
            if valid.sum() < max(5, window // 2):
                continue
            biases.append(float(np.std(r[valid] / p[valid], ddof=1)))
        if not biases:
            continue
        values = np.asarray(biases)
        mean_b.append(float(np.mean(values)))
        p5_b.append(float(np.percentile(values, 5)))
        p95_b.append(float(np.percentile(values, 95)))
        mrad_b.append(float(np.mean(np.abs(values - 1.0))))
    return {
        "mean_bias": np.asarray(mean_b), "p5_bias": np.asarray(p5_b),
        "p95_bias": np.asarray(p95_b), "mrad": np.asarray(mrad_b),
        "window": window,
    }


def trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Return a complete-window trailing mean aligned to *values*."""
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan)
    for end in range(window - 1, len(values)):
        sample = values[end - window + 1:end + 1]
        if np.isfinite(sample).all():
            result[end] = float(np.mean(sample))
    return result


def fixed_weight_portfolio_returns(
    returns: np.ndarray, portfolios: np.ndarray,
) -> np.ndarray:
    """Apply fixed ex-ante weights, treating unavailable stock returns as zero."""
    clean_returns = np.nan_to_num(
        returns, nan=0.0, posinf=0.0, neginf=0.0,
    )
    return clean_returns @ portfolios.T


def _summarize(
    stats: dict, smoothing_window: int | None = CNE5D_SMOOTHING_WINDOW,
) -> dict[str, float]:
    def mean(name: str) -> float:
        values = np.asarray(stats[name], dtype=float)
        if smoothing_window is not None:
            values = trailing_mean(values, smoothing_window)
        finite = values[np.isfinite(values)]
        return float(np.mean(finite)) if len(finite) else float("nan")

    return {
        name: mean(name)
        for name in ("mean_bias", "mrad", "p5_bias", "p95_bias")
    }


def _archive_dates(root: Path) -> list[str]:
    return sorted(
        path.stem.replace("exposures_", "")
        for path in root.glob("exposures_*.parquet")
    )


def _latest_archive_root(base: Path) -> Path:
    """Locate the newest versioned production exposure namespace."""
    from covariance_engine.exposure_history import MODEL_VERSION

    candidates = [base] + [path for path in base.glob("v*_*" ) if path.is_dir()]
    unique = list(dict.fromkeys(candidates))
    populated = []
    for path in unique:
        dates = _archive_dates(path)
        if not dates:
            continue
        try:
            manifest = json.loads(
                (path / "manifest.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            manifest = {}
        populated.append((dates, path, manifest.get("model_version")))
    if not populated:
        return base
    return max(
        populated,
        key=lambda item: (
            item[2] == MODEL_VERSION, item[0][-1], len(item[0]),
        ),
    )[1]


def _returns_matrix(
    prices: pl.DataFrame, dates: list[str], codes: list[str],
) -> np.ndarray:
    pivot = (
        prices.filter(pl.col("date").is_in(dates))
        .select("date", "code", "daily_return")
        .pivot(index="date", on="code", values="daily_return")
        .sort("date")
    )
    available = [column for column in pivot.columns if column != "date"]
    source = pivot.select(available).to_numpy()
    source_index = {code: index for index, code in enumerate(available)}
    result = np.full((len(dates), len(codes)), np.nan)
    for target, code in enumerate(codes):
        if code in source_index:
            result[:, target] = source[:, source_index[code]]
    return result


def _aligned_day(archive_root: Path, date: str, codes: list[str]):
    from covariance_engine.exposure_history import load_daily_exposure

    day = load_daily_exposure(archive_root, date)
    index = {code: position for position, code in enumerate(day.codes)}
    X = np.full((len(codes), 42), np.nan)
    caps = np.full(len(codes), np.nan)
    for target, code in enumerate(codes):
        source = index.get(code)
        if source is not None:
            X[target] = day.X[source]
            caps[target] = day.market_cap[source]
    return X, caps


def _portfolio_definitions(
    X: np.ndarray, caps: np.ndarray, path: Path,
) -> tuple[np.ndarray, list[str]]:
    if path.exists():
        saved = np.load(path, allow_pickle=True)
        return saved["weights"], saved["labels"].tolist()
    rng = np.random.default_rng(20260805)
    N = X.shape[0]
    weights, labels = [], []
    for index in range(100):
        w = rng.normal(size=N)
        w -= np.mean(w)
        w /= np.sum(np.abs(w))
        weights.append(w); labels.append(f"random_active_{index:03d}")
    for index in range(20):
        w = rng.exponential(size=N) * np.sqrt(np.maximum(caps, 0.0))
        w /= np.sum(w)
        weights.append(w); labels.append(f"long_only_{index:02d}")
    for style in range(32, 42):
        w = np.nan_to_num(X[:, style], nan=0.0)
        w -= np.mean(w)
        scale = np.sum(np.abs(w))
        if scale > 0:
            w /= scale
        weights.append(w); labels.append(f"active_style_{style - 32:02d}")
    ridge = X @ np.linalg.pinv(X.T @ X + 0.1 * np.eye(X.shape[1]))
    for index in range(10):
        target = rng.normal(size=X.shape[1])
        w = ridge @ target
        w -= np.mean(w)
        w /= np.sum(np.abs(w))
        weights.append(w); labels.append(f"robust_ridge_{index:02d}")
    matrix = np.asarray(weights)
    np.savez(path, weights=matrix, labels=np.asarray(labels, dtype=object))
    return matrix, labels


def _progress_message(
    name: str, completed: int, total: int, elapsed: float,
    processed: int | None = None,
) -> str:
    fraction = completed / total
    eta = elapsed / (processed or completed) * (total - completed)
    return (
        f"{name}: {completed}/{total} ({fraction:.1%}) "
        f"elapsed={elapsed / 60:.1f}m ETA={eta / 60:.1f}m"
    )


def _save_evaluation_checkpoint(
    path: Path,
    fingerprint: str,
    completed: int,
    predicted_factor: dict[str, np.ndarray],
    predicted_portfolio: dict[str, np.ndarray],
    predicted_specific: np.ndarray,
) -> None:
    payload = {
        "fingerprint": np.asarray(fingerprint),
        "completed": np.asarray(completed),
        "predicted_specific": predicted_specific,
    }
    for method in OBA_METHODS:
        payload[f"factor_{method}"] = predicted_factor[method]
        payload[f"portfolio_{method}"] = predicted_portfolio[method]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(path)


def _load_evaluation_checkpoint(
    path: Path, expected_fingerprint: str,
) -> dict | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["fingerprint"].item()) != expected_fingerprint:
            return None
        return {
            "completed": int(saved["completed"].item()),
            "predicted_specific": saved["predicted_specific"].copy(),
            "predicted_factor": {
                method: saved[f"factor_{method}"].copy()
                for method in OBA_METHODS
            },
            "predicted_portfolio": {
                method: saved[f"portfolio_{method}"].copy()
                for method in OBA_METHODS
            },
        }


def _evaluation_fingerprint(
    mode: str,
    dates: list[str],
    codes: list[str],
    factor_returns: np.ndarray,
    specific_returns: np.ndarray,
    portfolios: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    metadata = {
        "mode": mode,
        "dates": dates,
        "codes": codes,
        "methods": OBA_METHODS,
    }
    digest.update(json.dumps(
        metadata, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8"))
    for values in (factor_returns, specific_returns, portfolios):
        array = np.ascontiguousarray(values)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _evaluate_model(
    name: str,
    returns: np.ndarray,
    factor_returns: np.ndarray,
    specific_returns: np.ndarray,
    dates: list[str],
    codes: list[str],
    archive_root: Path,
    portfolios: np.ndarray,
    fixed_X: np.ndarray | None = None,
    fixed_caps: np.ndarray | None = None,
    forecast_stride: int = 1,
    checkpoint_path: Path | None = None,
    checkpoint_fingerprint: str | None = None,
) -> dict:
    from covariance_engine.factor_cov import compute_factor_covariance_methods
    from covariance_engine.specific_risk import compute_specific_risk

    if forecast_stride <= 0:
        raise ValueError("forecast_stride must be positive")

    forecast_dates = dates[RISK_LOOKBACK:]
    result = {
        "name": name, "dates": forecast_dates,
        "portfolio_ids": list(range(len(portfolios))), "methods": {},
    }
    realized_factor = factor_returns[RISK_LOOKBACK:]
    realized_specific = specific_returns[RISK_LOOKBACK:]
    realized_portfolio = fixed_weight_portfolio_returns(
        returns[RISK_LOOKBACK:], portfolios,
    )
    predicted_factor = {
        method: np.full_like(realized_factor, np.nan) for method in OBA_METHODS
    }
    predicted_portfolio = {
        method: np.full_like(realized_portfolio, np.nan) for method in OBA_METHODS
    }
    predicted_specific = np.full_like(realized_specific, np.nan)

    total_forecasts = len(dates) - RISK_LOOKBACK
    start_index = 0
    if checkpoint_path is not None:
        if forecast_stride != 1 or checkpoint_fingerprint is None:
            raise ValueError("checkpoints require stride 1 and a fingerprint")
        restored = _load_evaluation_checkpoint(
            checkpoint_path, checkpoint_fingerprint,
        )
        if restored is not None:
            start_index = restored["completed"]
            predicted_factor = restored["predicted_factor"]
            predicted_portfolio = restored["predicted_portfolio"]
            predicted_specific = restored["predicted_specific"]
            print(f"{name}: resumed {start_index}/{total_forecasts}", flush=True)

    sigma = None
    factor_covariances = None
    started = time.perf_counter()
    for output_index in range(start_index, total_forecasts):
        t = RISK_LOOKBACK + output_index
        X_t, caps_t = (
            (fixed_X, fixed_caps) if fixed_X is not None
            else _aligned_day(archive_root, dates[t - 1], codes)
        )
        if factor_covariances is None or output_index % forecast_stride == 0:
            history_valid = ~np.all(~np.isfinite(factor_returns[:t]), axis=1)
            factor_history = factor_returns[:t][history_valid]
            if len(factor_history) < RISK_LOOKBACK:
                continue
            sigma = compute_specific_risk(specific_returns[:t], caps_t)
            factor_covariances = compute_factor_covariance_methods(
                factor_history,
                methods=OBA_METHODS,
                n_simulations=100,
                seed=42,
                verbose=False,
            )
        predicted_specific[output_index] = sigma
        portfolio_specific = (portfolios ** 2) @ (sigma ** 2)
        for method in OBA_METHODS:
            F = factor_covariances[method]
            predicted_factor[method][output_index] = np.sqrt(
                np.maximum(np.diag(F), 0.0)
            )
            portfolio_X = portfolios @ np.nan_to_num(X_t, nan=0.0)
            systematic = np.einsum("pk,kl,pl->p", portfolio_X, F, portfolio_X)
            predicted_portfolio[method][output_index] = np.sqrt(
                np.maximum(systematic + portfolio_specific, 0.0)
            )
        completed = output_index + 1
        if checkpoint_path is not None and (
            completed % 10 == 0 or completed == total_forecasts
        ):
            _save_evaluation_checkpoint(
                checkpoint_path,
                checkpoint_fingerprint,
                completed,
                predicted_factor,
                predicted_portfolio,
                predicted_specific,
            )
        if completed % 10 == 0 or completed == total_forecasts:
            print(_progress_message(
                name, completed, total_forecasts,
                time.perf_counter() - started,
                processed=completed - start_index,
            ), flush=True)

    result["specific"] = _summarize(
        rolling_bias_stats(realized_specific, predicted_specific)
    )
    for method in OBA_METHODS:
        result["methods"][method] = {
            "pure_factors": _summarize(rolling_bias_stats(
                realized_factor, predicted_factor[method]
            )),
            "portfolios": _summarize(rolling_bias_stats(
                realized_portfolio, predicted_portfolio[method]
            )),
        }
    result["long_horizon_252d"] = {
        "specific": _summarize(
            rolling_bias_stats(
                realized_specific, predicted_specific,
                window=LONG_HORIZON_BIAS_WINDOW,
            ),
            smoothing_window=None,
        ),
        "methods": {
            method: {
                "pure_factors": _summarize(
                    rolling_bias_stats(
                        realized_factor, predicted_factor[method],
                        window=LONG_HORIZON_BIAS_WINDOW,
                    ),
                    smoothing_window=None,
                ),
                "portfolios": _summarize(
                    rolling_bias_stats(
                        realized_portfolio, predicted_portfolio[method],
                        window=LONG_HORIZON_BIAS_WINDOW,
                    ),
                    smoothing_window=None,
                ),
            }
            for method in OBA_METHODS
        },
    }
    return result


def _report_path(archive_root: Path, mode: str) -> Path:
    filenames = {
        "quick": "quick_evaluation.json",
        "strict": "strict_evaluation.json",
        "compare": "comparison_evaluation.json",
    }
    return archive_root / filenames[mode]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=tuple(EVALUATION_MODES),
        default=DEFAULT_EVALUATION_MODE,
    )
    parser.add_argument("--short-window-diagnostic", action="store_true")
    return parser


def main(
    mode: str = DEFAULT_EVALUATION_MODE,
    short_window_diagnostic: bool = False,
) -> int:
    from covariance_engine.exposure_history import load_daily_exposure
    from covariance_engine.factor_return import regress_exposure_archive

    if mode not in EVALUATION_MODES:
        raise ValueError(f"Unknown evaluation mode: {mode}")
    settings = EVALUATION_MODES[mode]
    stride = settings["stride"]

    root = Path(PROJECT_ROOT)
    price_path = root / "data" / "reference" / "price_history.parquet"
    archive_root = _latest_archive_root(root / "data" / "exposure_history")
    if not price_path.exists():
        print("STRICT CNE5D VALIDATION: LONG PRICE HISTORY MISSING")
        return 2
    prices = pl.read_parquet(price_path)
    price_days = prices["date"].n_unique()
    if not has_strict_history(price_days) and not short_window_diagnostic:
        print("STRICT CNE5D VALIDATION: NOT ENOUGH HISTORY")
        print(f"Required {STRICT_HISTORY_DAYS}; found {price_days}")
        return 2

    dates = _archive_dates(archive_root)
    if len(dates) < STRICT_ARCHIVE_DAYS:
        print("STRICT CNE5D VALIDATION: NOT ENOUGH DAILY EXPOSURES")
        print(f"Required {STRICT_ARCHIVE_DAYS}; found {len(dates)}")
        return 3
    if short_window_diagnostic:
        print("SHORT-WINDOW DIAGNOSTIC: NON-COMPARABLE")
    if mode != "strict":
        print(
            f"{mode.upper()} EVALUATION: DIAGNOSTIC, "
            f"RISK FORECAST STRIDE={stride}",
            flush=True,
        )
    latest = load_daily_exposure(archive_root, dates[-1])
    codes = latest.codes
    returns = _returns_matrix(prices, dates, codes)
    new_factor, new_specific = regress_exposure_archive(
        returns, dates, codes, archive_root, industry_count=31,
    )
    portfolio_path = archive_root / "evaluation_portfolios.npz"
    portfolios, labels = _portfolio_definitions(
        latest.X, latest.market_cap, portfolio_path
    )
    checkpoint_path = None
    checkpoint_fingerprint = None
    if mode == "strict":
        checkpoint_path = archive_root / "strict_evaluation.checkpoint.npz"
        checkpoint_fingerprint = _evaluation_fingerprint(
            mode,
            dates,
            codes,
            new_factor,
            new_specific,
            portfolios,
        )

    model_results = {}
    model_results["daily_exposure"] = _evaluate_model(
        "daily_exposure", returns, new_factor, new_specific, dates, codes,
        archive_root, portfolios,
        forecast_stride=stride,
        checkpoint_path=checkpoint_path,
        checkpoint_fingerprint=checkpoint_fingerprint,
    )
    if "terminal_exposure" in settings["models"]:
        from covariance_engine.factor_return import daily_cross_sectional_regression

        old_factor, old_specific = daily_cross_sectional_regression(
            returns, latest.X, latest.market_cap, industry_count=31,
        )
        model_results["terminal_exposure"] = _evaluate_model(
            "terminal_exposure",
            returns,
            old_factor,
            old_specific,
            dates,
            codes,
            archive_root,
            portfolios,
            fixed_X=latest.X,
            fixed_caps=latest.market_cap,
            forecast_stride=stride,
        )
        compare_models(
            model_results["terminal_exposure"],
            model_results["daily_exposure"],
        )

    report = {
        "mode": mode,
        "forecast_stride": stride,
        "complete": True,
        "models": model_results,
        "portfolio_labels": labels,
        "sample": {
        "price_days": price_days, "archive_days": len(dates),
        "forecast_days": len(dates) - RISK_LOOKBACK,
        "start": dates[0], "end": dates[-1],
        },
    }
    report_path = _report_path(archive_root, mode)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint_path.unlink()

    print(json.dumps(report["sample"], ensure_ascii=False, indent=2))
    for model in model_results.values():
        print(f"\n{model['name']}")
        print(f"  specific: {model['specific']}")
        for method, values in model["methods"].items():
            print(f"  {method}: {values}")
        print(f"  long_horizon_252d: {model['long_horizon_252d']}")
    print(f"\nReport: {report_path}")
    return 0


if __name__ == "__main__":
    args = _build_parser().parse_args()
    raise SystemExit(main(args.mode, args.short_window_diagnostic))
