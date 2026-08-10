import numpy as np
import pytest

import covariance_engine.pipeline as pipeline


def _save(root, date, value, run_metadata=None):
    one = np.array([[value]], dtype=float)
    pipeline.save_outputs(
        date, one, np.ones((1, 42)), np.eye(42), np.array([value]),
        ["a"], str(root), up_vol=np.array([value]), down_vol=np.array([value]),
        run_metadata=run_metadata,
    )


def test_saved_metadata_declares_proxy_sources(tmp_path):
    _save(tmp_path, "2026-08-05", 1.0, run_metadata={
        "data_mode": "proxy",
        "market_cap_source": "current_share_proxy",
        "liquidity_source": "amihud_amount_proxy",
        "point_in_time_grade": "partial",
    })

    meta = pipeline.get_latest(str(tmp_path))[-1]

    assert meta["data_mode"] == "proxy"
    assert meta["market_cap_source"] == "current_share_proxy"
    assert meta["liquidity_source"] == "amihud_amount_proxy"
    assert meta["point_in_time_grade"] == "partial"


def test_failed_output_write_keeps_previous_committed_run(tmp_path, monkeypatch):
    _save(tmp_path, "2026-08-01", 1.0)
    original = pipeline.np.save
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("disk failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline.np, "save", fail_second)
    with pytest.raises(OSError, match="disk failure"):
        _save(tmp_path, "2026-08-02", 2.0)

    latest = pipeline.get_latest(str(tmp_path))
    assert latest[-1]["date"] == "2026-08-01"
    assert latest[0][0, 0] == 1.0
