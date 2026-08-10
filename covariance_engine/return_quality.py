"""Historical stock-return validation and correction helpers."""
from __future__ import annotations

import polars as pl


CORRECTION_SCHEMA = {
    "code": pl.Utf8,
    "date": pl.Utf8,
    "original_return": pl.Float64,
    "corrected_return": pl.Float64,
    "status": pl.Utf8,
    "source": pl.Utf8,
    "checked_at": pl.Utf8,
}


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
