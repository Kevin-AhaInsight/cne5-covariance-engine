"""Tests for Sina adjusted-close return repair."""
import asyncio
from pathlib import Path

import numpy as np
import polars as pl

from covariance_engine.return_quality import (
    fetch_sina_adjusted_returns_from_cache,
)
from covariance_engine.sina_loader import (
    QFQ_URL,
    _fetch_one_adjusted,
    parse_sina_adjusted_closes,
)


def test_parse_sina_qianfuquan_payload():
    payload = (
        '[{total:2,data:{_2025_07_29:"13.790733",'
        '_2025_07_28:"13.740416"}}]'
    )

    result = parse_sina_adjusted_closes(payload, "sz.002594")

    assert result.select("code", "date").rows() == [
        ("sz.002594", "2025-07-28"),
        ("sz.002594", "2025-07-29"),
    ]
    assert result["adjusted_close"].to_list() == [13.740416, 13.790733]


def test_cached_sina_adjusted_closes_produce_ex_rights_return(tmp_path: Path):
    cache_dir = tmp_path / "sina_adjusted_parts"
    cache_dir.mkdir()
    pl.DataFrame({
        "code": ["sz.002594", "sz.002594"],
        "date": ["2025-07-28", "2025-07-29"],
        "adjusted_close": [13.740416, 13.790733],
    }).write_parquet(cache_dir / "002594.parquet")

    result = fetch_sina_adjusted_returns_from_cache(
        "sz.002594", "2025-07-29", "2025-07-29", cache_dir=cache_dir,
    )

    assert result["date"].to_list() == ["2025-07-29"]
    assert np.isclose(result["daily_return"][0], 0.0036619706419369624)


def test_adjusted_fetch_uses_sina_qianfuquan_endpoint():
    payload = '[{total:1,data:{_2025_07_29:"13.790733"}}]'
    calls = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def text(self):
            return payload

    class Session:
        def get(self, url):
            calls.append(url)
            return Response()

    result = asyncio.run(_fetch_one_adjusted("sz.002594", Session()))

    assert calls == [QFQ_URL.format("sz002594")]
    assert result["adjusted_close"].to_list() == [13.790733]
