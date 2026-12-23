"""Bound worker count independently of the number of input texts."""

from __future__ import annotations

import asyncio
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from moduagent.messages import FinishReason
from moduagent.runtime.context import AgentResult


async def run_batch(
    run: Callable[..., Awaitable[AgentResult]],
    texts: Sequence[str],
    *,
    max_concurrency: int,
    session_ids: Sequence[str] | None,
    store_history: bool = True,
    user_context: Mapping[str, Any] | None,
) -> list[AgentResult]:
    if type(max_concurrency) is not int or max_concurrency < 1:
        raise ValueError("max_concurrency must be a positive integer")
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise TypeError("texts must be a sequence of strings")
    inputs = tuple(texts)
    if not all(isinstance(text, str) for text in inputs):
        raise TypeError("every input must be a string")
    sessions = None
    if session_ids is not None:
        if isinstance(session_ids, (str, bytes)) or not isinstance(
            session_ids, Sequence
        ):
            raise TypeError("session_ids must be a sequence of strings")
        sessions = tuple(session_ids)
        if len(sessions) != len(inputs) or not all(
            isinstance(key, str) and key.strip() for key in sessions
        ):
            raise ValueError("provide one non-empty session ID per input")
        if len(set(sessions)) != len(sessions):
            raise ValueError("batch inputs need distinct session IDs")
    if type(store_history) is not bool:
        raise TypeError("store_history must be a bool")
    if not inputs:
        return []
    # Validate the entire request before scheduling any model or tool work.
    context = None if user_context is None else deepcopy(dict(user_context))
    results: list[AgentResult | None] = [None] * len(inputs)
    items = enumerate(inputs)

    async def worker() -> None:
        # Each next() runs on the same event loop without an intervening await.
        for index, text in items:
            results[index] = await run(
                text,
                session_id=sessions[index] if sessions is not None else None,
                user_context=deepcopy(context),
                store_history=store_history,
            )

    tasks = [
        asyncio.create_task(worker()) for _ in range(min(max_concurrency, len(inputs)))
    ]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return cast(list[AgentResult], results)


@dataclass(frozen=True, slots=True)
class BatchUsage:
    """Add one final result per run. Missing tool totals propagate as None."""

    runs: int = 0
    completed: int = 0
    waiting: int = 0
    model_turns: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    tool_requests: int | None = 0
    tool_invocations: int | None = 0
    tool_successes: int | None = 0
    tool_failures: int | None = 0
    tool_rejected: int | None = 0

    @property
    def failed(self) -> int:
        return self.runs - self.completed - self.waiting

    def add(self, result: AgentResult) -> BatchUsage:
        counters = result.run_usage

        def total(previous: int | None, name: str) -> int | None:
            value = counters.get(name)
            if previous is None or value is None:
                return None
            return previous + int(value)

        return BatchUsage(
            self.runs + 1,
            self.completed + (result.finish_reason is FinishReason.COMPLETED),
            self.waiting + (result.finish_reason is FinishReason.WAITING_FOR_APPROVAL),
            self.model_turns + int(counters.get("model_turns", 0)),
            self.tool_calls + int(counters.get("tool_calls", 0)),
            self.input_tokens + result.usage.input_tokens,
            self.output_tokens + result.usage.output_tokens,
            self.total_tokens + result.usage.total_tokens,
            total(self.tool_requests, "tool_requests"),
            total(self.tool_invocations, "tool_invocations"),
            total(self.tool_successes, "tool_successes"),
            total(self.tool_failures, "tool_failures"),
            total(self.tool_rejected, "tool_rejected"),
        )

    @classmethod
    def from_results(cls, results: Iterable[AgentResult]) -> BatchUsage:
        total = cls()
        for result in results:
            total = total.add(result)
        return total


async def _source(texts: Iterable[str]) -> AsyncIterator[str]:
    for text in texts:
        yield text


async def iter_batch(
    run: Callable[..., Awaitable[AgentResult]],
    texts: Iterable[str] | AsyncIterable[str],
    *,
    max_concurrency: int,
    user_context: Mapping[str, Any] | None,
    store_history: bool,
) -> AsyncIterator[tuple[int, AgentResult]]:
    """Bound live runs and outstanding input reads even for an infinite source."""
    if type(max_concurrency) is not int or max_concurrency < 1:
        raise ValueError("max_concurrency must be a positive integer")
    if isinstance(texts, (str, bytes)):
        raise TypeError("texts must be an iterable of strings")
    if type(store_history) is not bool:
        raise TypeError("store_history must be a bool")
    context = None if user_context is None else deepcopy(dict(user_context))
    source = aiter(texts) if isinstance(texts, AsyncIterable) else _source(texts)
    active: dict[asyncio.Future, int] = {}
    # One callback per occupied slot, including the outstanding input read.
    # Retain completion order even when the consumer stops pulling for a while.
    completed: asyncio.Queue[asyncio.Future] = asyncio.Queue(max_concurrency)
    reading = None
    index = 0
    exhausted = False
    try:
        while active or not exhausted:
            if not exhausted and reading is None and len(active) < max_concurrency:
                reading = asyncio.ensure_future(anext(source))
                reading.add_done_callback(completed.put_nowait)
            task = await completed.get()
            if task is not reading:
                yield active.pop(task), task.result()
                continue
            reading = None
            try:
                text = task.result()
            except StopAsyncIteration:
                exhausted = True
                continue
            if not isinstance(text, str):
                raise TypeError("every input must be a string")
            worker = asyncio.ensure_future(
                run(
                    text,
                    user_context=deepcopy(context),
                    store_history=store_history,
                )
            )
            active[worker] = index
            worker.add_done_callback(completed.put_nowait)
            index += 1
    finally:
        pending = set(active)
        if reading is not None:
            pending.add(reading)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        close = getattr(source, "aclose", None)
        if close is not None:
            await close()
