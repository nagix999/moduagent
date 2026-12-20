"""Interleave service events and engine emissions under one ownership rule."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import suppress

from moduagent.errors import ExecutionInvariantError
from moduagent.execution.base import EngineEmission, EngineOutcome
from moduagent.runtime.events import AgentEvent, EventType
from moduagent.runtime.services import RuntimeServices


TERMINAL_EVENT_TYPES = frozenset({EventType.RUN_COMPLETED, EventType.RUN_FAILED})


async def drive_engine(
    emissions: AsyncIterator[EngineEmission],
    services: RuntimeServices,
    *,
    run_id: str,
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
    try:
        while True:
            for event in services.drain_events():
                yield event

            ready = asyncio.create_task(services.wait_for_events())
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
            for event in services.drain_events():
                yield event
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
                for event in services.drain_after_events():
                    yield event
            pending = asyncio.create_task(anext(iterator))
    finally:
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

    for event in services.drain_events():
        yield event
    for event in services.drain_after_events():
        yield event
    if outcome is None:
        raise ExecutionInvariantError(
            "ExecutionEngine ended without a terminal outcome"
        )
    yield outcome
