"""Measure repeated nested JSON runs with an immediate offline model.

Run python benchmarks/structured_output.py [path-to-source-checkout].
Use the same Python environment for both versions. No network I/O is involved.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

from pydantic import BaseModel


class Product(BaseModel):
    label: str
    count: int
    tags: list[str]


class Response(BaseModel):
    ok: bool
    products: list[Product]
    warnings: dict[str, str]


async def measure(root: Path) -> None:
    if not (root / "moduagent" / "__init__.py").is_file():
        raise SystemExit("provide a ModuAgent source checkout")
    sys.path.insert(0, str(root))
    import moduagent as ma

    class Model:
        capabilities = ma.ModelCapabilities(streaming=False)
        calls = 0

        async def complete(self, request):
            self.calls += 1
            return ma.ModelResponse(
                ma.Message.assistant(
                    '{"ok":true,"products":[{"label":"pen","count":1,"tags":[]}],'
                    '"warnings":{}}'
                ),
                finish_reason="stop",
            )

    model = Model()
    agent = ma.Agent.create(
        model=model, instructions="Return inventory.", output=Response
    )
    elapsed = []
    for index in range(230):
        start = perf_counter_ns()
        result = await agent.run("Count")
        duration = perf_counter_ns() - start
        assert result.unwrap().products[0].count == 1
        if index >= 30:
            elapsed.append(duration / 1_000_000)
    assert model.calls == 230
    print(
        json.dumps(
            {
                "version": ma.__version__,
                "median_ms": statistics.median(elapsed),
                "samples": len(elapsed),
                "warmup": 30,
                "model_calls": model.calls,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1]
    )
    asyncio.run(measure(parser.parse_args().root.resolve()))
