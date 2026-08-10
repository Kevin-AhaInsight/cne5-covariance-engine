"""Sina Finance async K-line loader via SOCKS5 proxy pool.

1 HTTP GET per stock, aiohttp-socks + MiniRacer JS decoding.
Replaces baostock for price data — faster and no per-IP rate limit.

Performance: sessions are pooled (one per proxy) to avoid ~300ms SOCKS5
handshake per request.  MiniRacer (CPU-bound, not thread-safe) runs via
``asyncio.to_thread()`` so it never blocks the event loop.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import Optional

import aiohttp
import polars as pl
from aiohttp_socks import ProxyConnector
from py_mini_racer import MiniRacer
from akshare.stock.cons import hk_js_decode

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

KL_URL = "https://finance.sina.com.cn/realstock/company/{}/hisdata_klc2/klc_kl.js"

SCHEMA = {
    "code": pl.Utf8, "date": pl.Utf8,
    "open": pl.Float64, "high": pl.Float64, "low": pl.Float64,
    "close": pl.Float64, "preclose": pl.Float64,
    "volume": pl.Float64, "amount": pl.Float64,
}


def load_proxies(scores_path: str) -> list[str]:
    """Load SOCKS5 proxy URLs sorted by general score (best first)."""
    with open(scores_path) as f:
        raw = json.load(f)
    return sorted(raw, key=lambda u: -raw[u]["general"])


# ---------------------------------------------------------------------------
# MiniRacer helpers — CPU-bound, run in thread to avoid blocking event loop
# ---------------------------------------------------------------------------

def _miniracer_decode(raw_js: str) -> list:
    """Decode Sina JS payload with MiniRacer (sync, not thread-safe).

    Each call creates a fresh MiniRacer instance — they cannot be shared
    across threads, but running each decode in its own thread is safe.
    """
    js = MiniRacer()
    js.eval(hk_js_decode)
    return js.call("d", raw_js)


async def _decode_kl_text(text: str) -> list[dict]:
    """Parse Sina K-line JS response, offloading MiniRacer to a thread."""
    raw = text.split("=", 1)[1].rsplit(";", 1)[0].strip().strip('"')
    return await asyncio.to_thread(_miniracer_decode, raw)


# ---------------------------------------------------------------------------
# Async internals
# ---------------------------------------------------------------------------


async def _test_one_proxy(proxy_url: str) -> Optional[str]:
    """Quick connectivity check. Returns proxy_url if working, else None."""
    conn = ProxyConnector.from_url(proxy_url)
    timeout = aiohttp.ClientTimeout(total=8, connect=5)
    try:
        async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
            async with s.get(KL_URL.format("sh600519")) as r:
                if r.status == 200 and len(await r.text()) > 5000:
                    return proxy_url
    except Exception:
        pass
    return None


async def _test_proxies(proxies: list[str], concurrency: int = 50) -> list[str]:
    """Test all proxies in parallel, return working ones."""
    sem = asyncio.Semaphore(concurrency)

    async def _test(p):
        async with sem:
            return await _test_one_proxy(p)

    results = await asyncio.gather(*[_test(p) for p in proxies])
    return [p for p in results if p is not None]


async def _fetch_one(code: str, session: aiohttp.ClientSession) -> list[dict]:
    """Fetch K-line history for one stock via a pre-created session."""
    sina_code = code.replace(".", "")
    try:
        async with session.get(KL_URL.format(sina_code)) as r:
            if r.status != 200:
                return []
            text = await r.text()
            if len(text) < 100:
                return []

        data = await _decode_kl_text(text)

        # Sina only includes prevclose for ~27 oldest entries.
        # Compute it from the previous row's close instead.
        data_sorted = sorted(data, key=lambda e: e.get("date", ""))

        rows = []
        prev_close = None
        for e in data_sorted:
            try:
                c = float(e["close"])
                if prev_close is not None:
                    pc = prev_close
                elif "prevclose" in e:
                    pc = float(e["prevclose"])
                else:
                    pc = float(e["open"])
                rows.append({
                    "code": code,
                    "date": e["date"][:10],
                    "open": float(e["open"]),
                    "high": float(e["high"]),
                    "low": float(e["low"]),
                    "close": c,
                    "preclose": pc,
                    "volume": float(e["volume"]),
                    "amount": float(e.get("amount", 0)),
                })
                prev_close = c
            except (ValueError, KeyError, TypeError):
                continue
        return rows
    except Exception:
        return []


async def _fetch_all(
    codes: list[str],
    proxies: list[str],
    concurrency: int = 15,
) -> list[dict]:
    """Fetch K-line for all codes, round-robining proxies with retry.

    Sessions are pre-created (one per proxy) so connection/SOCKS5 handshake
    is amortized across all requests to the same proxy.
    """
    sem = asyncio.Semaphore(concurrency)
    n_px = len(proxies)

    # ── session pool: one session per proxy ──────────────────────────
    sessions: dict[str, aiohttp.ClientSession] = {}
    for px in proxies:
        conn = ProxyConnector.from_url(px)
        timeout = aiohttp.ClientTimeout(total=25, connect=10)
        sessions[px] = aiohttp.ClientSession(connector=conn, timeout=timeout)

    try:

        async def _worker(i: int, code: str):
            async with sem:
                for attempt in range(3):
                    px = proxies[(i + attempt) % n_px]
                    result = await _fetch_one(code, sessions[px])
                    if result:
                        return result
                return []

        tasks = [asyncio.create_task(_worker(i, c)) for i, c in enumerate(codes)]
        all_rows = []
        done = 0
        t0 = time.perf_counter()

        for coro in asyncio.as_completed(tasks):
            rows = await coro
            if rows:
                all_rows.extend(rows)
            done += 1
            if done % 500 == 0:
                elapsed = time.perf_counter() - t0
                eta = elapsed / done * (len(codes) - done)
                n_stocks = len({r["code"] for r in all_rows})
                print(f"  {done}/{len(codes)} ({done / len(codes) * 100:.0f}%)  "
                      f"{n_stocks} stocks  {len(all_rows)} rows  "
                      f"ETA {eta / 60:.1f}min")

        return all_rows

    finally:
        for s in sessions.values():
            await s.close()


# ---------------------------------------------------------------------------
# Public sync entry point
# ---------------------------------------------------------------------------


def fetch_sina_klines(
    codes: list[str],
    scores_path: str,
    concurrency: int = 15,
    min_proxies: int = 5,
) -> pl.DataFrame:
    """Sync entry point: test proxies, fetch all K-lines, return DataFrame.

    Parameters
    ----------
    codes : list[str]
        Stock codes in baostock format (sh.600519, sz.000001).
    scores_path : str
        Path to scores.json proxy pool.
    concurrency : int
        Max simultaneous HTTP connections.
    min_proxies : int
        Minimum working proxies required.

    Returns
    -------
    pl.DataFrame
        Columns: code, date, open, high, low, close, preclose, volume, amount.
    """
    t0 = time.perf_counter()
    proxies = load_proxies(scores_path)
    print(f"Loaded {len(proxies)} proxies")

    print("Testing proxies...")
    t1 = time.perf_counter()
    working = asyncio.run(_test_proxies(proxies))
    dt_test = time.perf_counter() - t1
    print(f"  {len(working)} working ({dt_test:.1f}s)")

    if len(working) < min_proxies:
        raise RuntimeError(
            f"Need {min_proxies} working proxies, got {len(working)}"
        )

    print(f"Fetching {len(codes)} stocks "
          f"({concurrency} concurrent, {len(working)} proxies)...")
    t1 = time.perf_counter()
    rows = asyncio.run(_fetch_all(codes, working, concurrency))

    # Second pass: retry failed codes
    done_codes = {r["code"] for r in rows}
    failed = [c for c in codes if c not in done_codes]
    if failed:
        print(f"Pass 2: retrying {len(failed)} failed stocks...")
        rows2 = asyncio.run(_fetch_all(failed, working, concurrency))
        rows.extend(rows2)
    dt_fetch = time.perf_counter() - t1

    n_stocks = len({r["code"] for r in rows})
    dt_total = time.perf_counter() - t0
    print(f"  {len(rows)} rows, {n_stocks} stocks "
          f"(test={dt_test:.1f}s fetch={dt_fetch:.1f}s total={dt_total:.1f}s)")

    if not rows:
        return pl.DataFrame(schema=SCHEMA)

    df = pl.DataFrame(rows, schema=SCHEMA)
    return df.with_columns(pl.lit(None).cast(pl.Float64).alias("turn"))
