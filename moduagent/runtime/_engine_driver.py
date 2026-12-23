"""Interleave service events and engine emissions under one ownership rule."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import suppress

from moduagent.errors import ExecutionInvariantError
from moduagent.execution.base import EngineEmission, EngineOutcome
from moduagent.persistence._lease import RedisRunLease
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
    lease: RedisRunLease | None = None,
    outcome_only: bool = False,
) -> AsyncGenerator[AgentEvent | EngineOutcome, None]:
    """Publish ordered events, then return exactly one validated outcome.

    Service events have already been published. The engine can also yield a
    previously published event, so the coordinator supplies its deduplicator.
    The caller owns terminal publication and closes this generator on exit.
    """

    iterator = aiter(emissions)
    outcome = None
    pending = asyncio.create_task(anext(iterator))
    loop = asyncio.get_running_loop()
    expired = False

    def expire() -> None:
        # The consumer can be paused at a yield while the engine is running.
        # Cancel only our pending read, never the consumer's task.
        nonlocal expired
        expired = True
        if not pending.done():
            pending.cancel()

    def revoke(_: asyncio.Future[None]) -> None:
        if not pending.done():
            pending.cancel()

    if lease is not None:
        lease.lost.add_done_callback(revoke)
    timer = loop.call_at(deadline, expire)
    try:
        while True:
            await events.wait_for_activity(pending)
            if lease is not None:
                lease.check()
            if expired or loop.time() >= deadline:
                raise asyncio.TimeoutError
            batch = events.drain_events()
            if batch:
                for event in batch:
                    if lease is not None:
                        lease.check()
                    yield event
                # More events may have arrived during a yield. Drain those
                # before publishing the subsequent engine emission.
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
                if outcome_only:
                    raise ExecutionInvariantError(
                        "outcome-only engines cannot emit events"
                    )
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
            if lease is not None:
                lease.check()
            pending = asyncio.create_task(anext(iterator))
    finally:
        timer.cancel()
        if lease is not None:
            lease.lost.remove_done_callback(revoke)
        # Collect finished tasks too. The engine may have failed while the
        # consumer was suspended at a yield or while closing the stream.
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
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
