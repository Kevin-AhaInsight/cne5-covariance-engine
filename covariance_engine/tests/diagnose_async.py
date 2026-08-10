"""Diagnostic script: measure async performance bottlenecks in sina_loader and fundamental_loader.

Tests:
  1. Connection overhead: session-per-request vs shared session
  2. MiniRacer blocking impact on event loop
  3. Fundamental loader parallelism (ThreadPool vs asyncio)
  4. Proxy test parallelism
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import aiohttp
from aiohttp_socks import ProxyConnector

# ---- config ----
TEST_CODES = ["sh.600519", "sh.600036", "sz.000001", "sh.601318", "sz.000858"]
# NOTE: __file__ garbled on Windows with Chinese paths; hardcode project root
PROJECT_ROOT = r"C:\Users\86186\Desktop\协方差矩阵开发"
SCORES_PATH = os.path.join(PROJECT_ROOT, "scores.json")
N_TRIALS = 3

KL_URL = "https://finance.sina.com.cn/realstock/company/{}/hisdata_klc2/klc_kl.js"


def fmt_t(t):
    return f"{t:.2f}s" if t >= 1 else f"{t*1000:.0f}ms"


# ═══════════════════════════════════════════════════════════════════════════
# Test 1: Session-per-request vs shared session connection overhead
# ═══════════════════════════════════════════════════════════════════════════

async def _test_cold_session(code: str, proxy_url: str) -> float:
    """New session per request (current code pattern)."""
    sina_code = code.replace(".", "")
    conn = ProxyConnector.from_url(proxy_url)
    timeout = aiohttp.ClientTimeout(total=25, connect=10)
    t0 = time.perf_counter()
    try:
        async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
            async with s.get(KL_URL.format(sina_code)) as r:
                if r.status == 200:
                    await r.text()
    except Exception:
        pass
    return time.perf_counter() - t0


async def _test_warm_session(code: str, session: aiohttp.ClientSession) -> float:
    """Reuse existing session."""
    sina_code = code.replace(".", "")
    t0 = time.perf_counter()
    try:
        async with session.get(KL_URL.format(sina_code)) as r:
            if r.status == 200:
                await r.text()
    except Exception:
        pass
    return time.perf_counter() - t0


async def test_session_overhead(proxy_url: str):
    """Compare cold (new session) vs warm (reused session) per-request latency."""
    print("\n" + "=" * 70)
    print("  TEST 1: Session-per-request vs Shared Session")
    print("=" * 70)

    # --- cold: new session each time ---
    cold_times = []
    for _ in range(N_TRIALS):
        for code in TEST_CODES:
            cold_times.append(await _test_cold_session(code, proxy_url))

    cold_avg = sum(cold_times) / len(cold_times)
    print(f"\n  Cold (new session per req):  avg={fmt_t(cold_avg)}  "
          f"min={fmt_t(min(cold_times))}  max={fmt_t(max(cold_times))}")

    # --- warm: one shared session ---
    conn = ProxyConnector.from_url(proxy_url)
    timeout = aiohttp.ClientTimeout(total=25, connect=10)
    warm_times = []
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        # First request is still cold (establishes connection)
        _ = await _test_warm_session(TEST_CODES[0], session)
        for _ in range(N_TRIALS):
            for code in TEST_CODES:
                warm_times.append(await _test_warm_session(code, session))

    warm_avg = sum(warm_times) / len(warm_times)
    print(f"  Warm (shared session):      avg={fmt_t(warm_avg)}  "
          f"min={fmt_t(min(warm_times))}  max={fmt_t(max(warm_times))}")
    print(f"  Speedup: {cold_avg / warm_avg:.1f}x")


# ═══════════════════════════════════════════════════════════════════════════
# Test 2: True concurrency check (shared session, 15 concurrent)
# ═══════════════════════════════════════════════════════════════════════════

async def test_concurrency_throughput(proxy_url: str, n_stocks: int = 50):
    """Measure effective throughput under different concurrency levels."""
    print("\n" + "=" * 70)
    print("  TEST 2: Throughput at Various Concurrency Levels")
    print("=" * 70)

    codes = TEST_CODES * (n_stocks // len(TEST_CODES) + 1)
    codes = codes[:n_stocks]

    conn = ProxyConnector.from_url(proxy_url)
    timeout = aiohttp.ClientTimeout(total=25, connect=10)

    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        for conc in [1, 3, 5, 10, 15]:
            sem = asyncio.Semaphore(conc)

            async def worker(code):
                async with sem:
                    sina_code = code.replace(".", "")
                    t0 = time.perf_counter()
                    try:
                        async with session.get(KL_URL.format(sina_code)) as r:
                            if r.status == 200:
                                await r.text()
                    except Exception:
                        pass
                    return time.perf_counter() - t0

            t0 = time.perf_counter()
            results = await asyncio.gather(*[worker(c) for c in codes])
            elapsed = time.perf_counter() - t0
            success = sum(1 for t in results if t < 25)
            avg_lat = sum(results) / len(results)
            theoretical = sum(results) / conc  # if perfectly parallel

            print(f"  conc={conc:>2}: {elapsed:.1f}s total, "
                  f"{n_stocks / elapsed:.1f} req/s, "
                  f"avg latency={fmt_t(avg_lat)}, "
                  f"success={success}/{n_stocks}")


# ═══════════════════════════════════════════════════════════════════════════
# Test 3: MiniRacer overhead
# ═══════════════════════════════════════════════════════════════════════════

async def test_miniracer_overhead():
    """Measure MiniRacer init + JS eval cost."""
    print("\n" + "=" * 70)
    print("  TEST 3: MiniRacer Instantiation + JS Decode Cost")
    print("=" * 70)

    from py_mini_racer import MiniRacer
    from akshare.stock.cons import hk_js_decode

    # Time MiniRacer creation
    times_create = []
    for _ in range(20):
        t0 = time.perf_counter()
        MiniRacer()
        times_create.append(time.perf_counter() - t0)
    print(f"\n  MiniRacer() create: avg={fmt_t(sum(times_create)/len(times_create))}  "
          f"min={fmt_t(min(times_create))}  max={fmt_t(max(times_create))}")

    # Time JS eval with sample data
    js = MiniRacer()
    js.eval(hk_js_decode)
    sample_raw = "d(" + json.dumps([{"date": "2026-07-25", "open": "10.5", "high": "11.0",
                                      "low": "10.2", "close": "10.8", "volume": "12345678",
                                      "amount": "130000000"}]) + ")"
    times_eval = []
    for _ in range(100):
        t0 = time.perf_counter()
        js.call("d", sample_raw)
        times_eval.append(time.perf_counter() - t0)
    print(f"  JS call('d', ...):      avg={fmt_t(sum(times_eval)/len(times_eval))}  "
          f"min={fmt_t(min(times_eval))}  max={fmt_t(max(times_eval))}")


# ═══════════════════════════════════════════════════════════════════════════
# Test 4: Fundamental loader parallelism audit
# ═══════════════════════════════════════════════════════════════════════════

def test_fundamental_parallelism():
    """Check if ThreadPoolExecutor actually parallelizes akshare calls."""
    print("\n" + "=" * 70)
    print("  TEST 4: Fundamental Loader ThreadPool Throughput")
    print("=" * 70)

    import akshare as ak

    AK_TEST_CODES = ["600519", "000001", "600036", "000858", "601318"]

    # Single-thread baseline
    t0 = time.perf_counter()
    for c in AK_TEST_CODES:
        try:
            ak.stock_financial_abstract(symbol=c)
        except Exception:
            pass
    single_time = time.perf_counter() - t0

    # Multi-thread
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(ak.stock_financial_abstract, symbol=c): c for c in AK_TEST_CODES * 2}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception:
                pass
    multi_time = time.perf_counter() - t0

    print(f"\n  Serial (5 stocks):    {fmt_t(single_time)}")
    print(f"  ThreadPool (5w, 10req): {fmt_t(multi_time)}")
    if single_time > 0:
        print(f"  Estimated speedup:    {(single_time * 2) / multi_time:.1f}x "
              f"(expect ~5x if truly parallel)")


# ═══════════════════════════════════════════════════════════════════════════
# Test 5: Sina loader full fetch — timing breakdown
# ═══════════════════════════════════════════════════════════════════════════

async def test_sina_timing_breakdown():
    """Single-stock timing breakdown: proxy test, DNS, connect, download, JS decode."""
    print("\n" + "=" * 70)
    print("  TEST 5: Sina Single-Stock Timing Breakdown")
    print("=" * 70)

    from py_mini_racer import MiniRacer
    from akshare.stock.cons import hk_js_decode

    with open(SCORES_PATH) as f:
        proxies = json.load(f)
    proxy_url = list(proxies.keys())[0]

    code = "sh.600519"
    sina_code = code.replace(".", "")

    # --- OLD pattern: new session + MiniRacer in async ---
    t_total_old = time.perf_counter()
    conn = ProxyConnector.from_url(proxy_url)
    timeout = aiohttp.ClientTimeout(total=25, connect=10)
    t_conn_old = time.perf_counter()
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
        async with s.get(KL_URL.format(sina_code)) as r:
            t_resp_old = time.perf_counter()
            text = await r.text()
    t_dl_old = time.perf_counter()
    raw = text.split("=", 1)[1].rsplit(";", 1)[0].strip().strip('"')
    js = MiniRacer()
    js.eval(hk_js_decode)
    t_js_ready_old = time.perf_counter()
    data_old = js.call("d", raw)
    t_js_done_old = time.perf_counter()
    total_old = time.perf_counter() - t_total_old

    # --- NEW pattern: shared session + MiniRacer via to_thread ---
    from covariance_engine.sina_loader import _decode_kl_text

    conn2 = ProxyConnector.from_url(proxy_url)
    timeout2 = aiohttp.ClientTimeout(total=25, connect=10)
    async with aiohttp.ClientSession(connector=conn2, timeout=timeout2) as s2:
        t_total_new = time.perf_counter()
        t_conn_new = time.perf_counter()
        async with s2.get(KL_URL.format(sina_code)) as r:
            t_resp_new = time.perf_counter()
            text2 = await r.text()
        t_dl_new = time.perf_counter()
        data_new = await _decode_kl_text(text2)
    t_js_done_new = time.perf_counter()
    total_new = time.perf_counter() - t_total_new

    print(f"\n  {'Phase':<25} {'OLD':>10} {'NEW':>10}")
    print(f"  {'─'*45}")
    print(f"  {'connect+headers':<25} {fmt_t(t_resp_old - t_conn_old):>10} {fmt_t(t_resp_new - t_conn_new):>10}")
    print(f"  {'download_body':<25} {fmt_t(t_dl_old - t_resp_old):>10} {fmt_t(t_dl_new - t_resp_new):>10}")
    print(f"  {'miniracer+decode':<25} {fmt_t(t_js_done_old - t_dl_old):>10} {fmt_t(t_js_done_new - t_dl_new):>10}")
    print(f"  {'─'*45}")
    print(f"  {'TOTAL':<25} {fmt_t(total_old):>10} {fmt_t(total_new):>10}")
    print(f"\n  OLD rows={len(data_old)}  NEW rows={len(data_new)}")


# ═══════════════════════════════════════════════════════════════════════════
# Test 6: Proxy pool quality audit
# ═══════════════════════════════════════════════════════════════════════════

async def test_proxy_pool_health():
    """Test a sample of proxies and report latency distribution."""
    print("\n" + "=" * 70)
    print("  TEST 6: Proxy Pool Health (sample 30)")
    print("=" * 70)

    with open(SCORES_PATH) as f:
        proxies = json.load(f)
    proxy_list = sorted(proxies.keys(), key=lambda p: -proxies[p]["general"])[:30]

    results = []

    async def _check_proxy(px):
        conn = ProxyConnector.from_url(px)
        timeout = aiohttp.ClientTimeout(total=8, connect=5)
        t0 = time.perf_counter()
        try:
            async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
                async with s.get(KL_URL.format("sh600519")) as r:
                    if r.status == 200:
                        await r.text()
                        results.append((px, time.perf_counter() - t0))
        except Exception:
            results.append((px, None))
        return None

    # Test proxies 5 at a time to avoid overwhelming local network
    for batch_start in range(0, len(proxy_list), 5):
        batch = proxy_list[batch_start:batch_start + 5]
        await asyncio.gather(*[_check_proxy(p) for p in batch])

    working = [(p, t) for p, t in results if t is not None]
    failed = len(results) - len(working)

    print(f"\n  Working: {len(working)}/{len(results)}  Failed: {failed}")
    if working:
        times = [t for _, t in working]
        times.sort()
        print(f"  Latency: min={fmt_t(times[0])}  p25={fmt_t(times[len(times)//4])}"
              f"  p50={fmt_t(times[len(times)//2])}"
              f"  p75={fmt_t(times[len(times)*3//4])}  max={fmt_t(times[-1])}")
        print(f"  Avg latency: {fmt_t(sum(times)/len(times))}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

async def main():
    print("=" * 70)
    print("  Async Performance Diagnostic")
    print("=" * 70)

    with open(SCORES_PATH) as f:
        proxies = json.load(f)

    # Pick best proxy for tests
    proxy_list = sorted(proxies.keys(), key=lambda p: -proxies[p]["general"])
    proxy_url = proxy_list[0]
    print(f"\n  Using proxy: {proxy_url} (score={proxies[proxy_url]['general']:.3f})")

    # Run tests
    await test_session_overhead(proxy_url)
    await test_concurrency_throughput(proxy_url, n_stocks=30)
    await test_miniracer_overhead()
    test_fundamental_parallelism()
    await test_sina_timing_breakdown()
    await test_proxy_pool_health()

    print("\n" + "=" * 70)
    print("  Diagnostic complete")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
