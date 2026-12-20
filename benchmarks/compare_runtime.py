"""Compare identical offline workloads on the PR and its base checkout."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path


def sample(root: Path) -> dict[str, float]:
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/performance_v042.py",
            "--iterations",
            "60",
            "--warmup",
            "10",
        ],
        cwd=root,
        env={**os.environ, "PYTHONHASHSEED": "0"},
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    runs = json.loads(result.stdout)["runtime_configurations"]
    return {key: run["elapsed"]["median_ms"] for key, run in runs.items()}


def compare(base: Path, candidate: Path) -> None:
    # Reverse the order each round to distribute warm caches and CPU drift.
    pairs = []
    for index in range(4):
        if index % 2:
            after, before = sample(candidate), sample(base)
        else:
            before, after = sample(base), sample(candidate)
        if before.keys() != after.keys():
            raise ValueError("runtime benchmark configurations do not match")
        pairs.append((before, after))

    for key in sorted(pairs[0][0]):
        old = statistics.median(a[key] for a, _ in pairs)
        new = statistics.median(b[key] for _, b in pairs)
        slower = sum(b[key] > a[key] * 1.15 for a, b in pairs)
        # Timings on shared runners are advisory. I/O counts are hard gates.
        prefix = "::warning::" if slower >= 3 and new > old * 1.15 else ""
        print(f"{prefix}{key} {old:.3f} -> {new:.3f} ms ({new / old - 1:+.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="base source checkout")
    args = parser.parse_args()
    compare(args.base.resolve(), Path(__file__).resolve().parents[1])
