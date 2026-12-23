import asyncio
import runpy
from pathlib import Path

import pytest


def test_bounded_soak_counts_and_drains():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "operations.py"
    measure = runpy.run_path(str(path))["measure"]
    report = asyncio.run(measure(count=12, concurrency=3))
    assert report["completed"] == report["recent_samples"] == 12
    assert 1 <= report["peak_model_calls"] <= 3
    assert report["history"] == {"sessions": 0, "total_bytes": 0}
    assert 0 <= report["recent_p50_ms"] <= report["recent_p99_ms"]
    with pytest.raises(ValueError):
        asyncio.run(measure(seconds=float("nan")))
    with pytest.raises(ValueError):
        asyncio.run(measure(count=0))
