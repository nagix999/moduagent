"""Bounded offline soak. Run python -m benchmarks.operations --seconds 120 --trace."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import time
import tracemalloc
from collections import deque

import moduagent as m


class LocalModel:
    capabilities = m.ModelCapabilities(streaming=False)
    active = 0
    peak = 0

    async def complete(self, request):
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            await asyncio.sleep(0.01)
            return m.ModelResponse(m.Message.assistant("OK"))
        finally:
            self.active -= 1


async def measure(*, count=None, seconds=None, concurrency=8, trace=False):
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("expected positive concurrency")
    if count is not None and seconds is not None:
        raise ValueError("specify a count or duration")
    if seconds is not None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("expected a positive duration")
    else:
        count = 1000 if count is None else count
        if type(count) is not int or count < 1:
            raise ValueError("expected a positive count")

    history = m.InMemoryConversationStore()
    model = LocalModel()
    agent = m.Agent.create(
        model=model, instructions="Acknowledge.", conversation_store=history
    )
    latencies = deque(maxlen=1000)
    pending = {}
    completed = 0

    def inputs():
        index = 0
        while True:
            if seconds is None:
                if index >= count:
                    return
            elif index and time.perf_counter() - start >= seconds:
                return
            pending[index] = time.perf_counter()
            yield "Q"
            index += 1

    if trace:
        if tracemalloc.is_tracing():
            raise RuntimeError("run traced measurements in a separate process")
        tracemalloc.start()
    try:
        async for _, result in agent.iter_many(
            ("warmup" for _ in range(2 * concurrency)), max_concurrency=concurrency
        ):
            result.unwrap()
        model.peak = 0
        if trace:
            gc.collect()
            baseline = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
        start = time.perf_counter()
        async for index, result in agent.iter_many(
            inputs(), max_concurrency=concurrency, store_history=False
        ):
            latencies.append(1000 * (time.perf_counter() - pending.pop(index)))
            if result.unwrap() != "OK":
                raise RuntimeError("unexpected offline result")
            completed += 1
        elapsed = time.perf_counter() - start
        if pending or not completed or (count is not None and completed != count):
            raise RuntimeError("missing results")
        usage = dict(await history.stats())
        if model.active or model.peak > concurrency or any(usage.values()):
            raise RuntimeError("unexpected retained history or active model calls")
        report = {
            "moduagent": m.__version__,
            "completed": completed,
            "elapsed_seconds": round(elapsed, 3),
            "peak_model_calls": model.peak,
            "concurrency": concurrency,
            "history": usage,
            "trace": trace,
        }
        if trace:
            gc.collect()
            current, peak = tracemalloc.get_traced_memory()
            report.update(
                post_warmup_delta_bytes=current - baseline, peak_traced_bytes=peak
            )
        ordered = sorted(latencies)
        report["recent_samples"] = len(ordered)
        for p in (50, 95, 99):
            rank = math.ceil(len(ordered) * p / 100)
            report[f"recent_p{p}_ms"] = round(ordered[rank - 1], 3)
        return report
    finally:
        if trace:
            tracemalloc.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--count", type=int)
    limit.add_argument("--seconds", type=float)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--trace", action="store_true")
    print(json.dumps(asyncio.run(measure(**vars(parser.parse_args())))))
