"""Stock-return coverage checks used by the production data loader."""
from __future__ import annotations

import numpy as np
import polars as pl

from covariance_engine.errors import RiskModelInputError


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
