"""Bound worker count independently of the number of input texts."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any, cast

from moduagent.runtime.context import AgentResult


async def run_batch(
    run: Callable[..., Awaitable[AgentResult]],
    texts: Sequence[str],
    *,
    max_concurrency: int,
    session_ids: Sequence[str] | None,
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
