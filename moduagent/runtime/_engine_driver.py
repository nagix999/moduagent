"""Interleave service events and engine emissions under one ownership rule."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import suppress

from moduagent.errors import ExecutionInvariantError
from moduagent.execution.base import EngineEmission, EngineOutcome
from moduagent.runtime._event_dispatcher import TERMINAL_EVENT_TYPES
from moduagent.runtime._services.events import EventBuffer
from moduagent.runtime.events import AgentEvent


async def drive_engine(
    emissions: AsyncIterator[EngineEmission],
    events: EventBuffer,
    *,
    run_id: str,
    deadline: float,
    publish: Callable[[AgentEvent], Awaitable[AgentEvent]],
) -> AsyncGenerator[AgentEvent | EngineOutcome, None]:
    """Publish ordered events, then return exactly one validated outcome.

    Service events have already been published. The engine can also yield a
    previously published event, so the coordinator supplies its deduplicator.
    The caller owns terminal publication and closes this generator on exit.
    """

    iterator = aiter(emissions)
    outcome = None
    pending = asyncio.create_task(anext(iterator))
    ready = None
    loop = asyncio.get_running_loop()
    expired = False

    def expire() -> None:
        # The consumer can be paused at a yield while the engine is running.
        # Cancel only our pending read, never the consumer's task.
        nonlocal expired
        expired = True
        if not pending.done():
            pending.cancel()

    timer = loop.call_at(deadline, expire)
    try:
        while True:
            for event in events.drain_events():
                yield event

            if expired or loop.time() >= deadline:
                raise asyncio.TimeoutError
            ready = asyncio.create_task(events.wait_for_events())
            done, _ = await asyncio.wait(
                (pending, ready),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if ready not in done:
                ready.cancel()
                await asyncio.gather(ready, return_exceptions=True)
            else:
                await ready
            ready = None
            for event in events.drain_events():
                yield event
            if expired:
                raise asyncio.TimeoutError
            if not pending.done():
                continue

            try:
                emission = pending.result()
            except StopAsyncIteration:
                break
            if not isinstance(emission, EngineEmission):
                raise TypeError("ExecutionEngine must yield EngineEmission")
            if outcome is not None:
                raise ExecutionInvariantError(
                    "ExecutionEngine emitted more than one outcome"
                    if emission.event is None
                    else "ExecutionEngine emitted an event after its outcome"
                )
            if emission.event is None:
                outcome = emission.outcome
            else:
                if emission.event.type in TERMINAL_EVENT_TYPES:
                    raise ExecutionInvariantError(
                        "terminal events are owned by RunCoordinator"
                    )
                if emission.event.run_id != run_id:
                    raise ExecutionInvariantError(
                        "ExecutionEngine emitted an event for another run"
                    )
                yield await publish(emission.event)
                for event in events.drain_after_events():
                    yield event
            if expired or loop.time() >= deadline:
                raise asyncio.TimeoutError
            pending = asyncio.create_task(anext(iterator))
    finally:
        timer.cancel()
        # Collect finished tasks too. The engine may have failed while the
        # consumer was suspended at a yield or while closing the stream.
        tasks = [pending] if ready is None else [pending, ready]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        close = getattr(iterator, "aclose", None)
        if callable(close):
            with suppress(Exception):
                await close()

    for event in events.drain_events():
        yield event
    for event in events.drain_after_events():
        yield event
    if outcome is None:
        raise ExecutionInvariantError(
            "ExecutionEngine ended without a terminal outcome"
        )
    yield outcome
