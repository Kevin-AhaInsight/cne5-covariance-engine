"""Run the public covariance pipeline against the newest local price cache."""
from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def latest_cached_date() -> str:
    files = sorted((PROJECT_ROOT / "data" / "raw").glob("price_*.parquet"))
    if not files:
        raise FileNotFoundError("No data/raw/price_*.parquet cache is available")
    return files[-1].stem.removeprefix("price_")


if __name__ == "__main__":
    from covariance_engine.pipeline import compute_covariance

    target_date = os.environ.get("COVARIANCE_CACHE_DATE", latest_cached_date())
    sigma_matrix, exposures, factor_cov, specific_risk, codes = (
        compute_covariance(target_date)
    )
    print(
        "Cached pipeline verified:",
        f"date={target_date}",
        f"stocks={len(codes)}",
        f"Sigma={sigma_matrix.shape}",
        f"X={exposures.shape}",
        f"F={factor_cov.shape}",
        f"specific={specific_risk.shape}",
    )
