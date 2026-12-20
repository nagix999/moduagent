from __future__ import annotations

import asyncio

from moduagent.runtime.events import AgentEvent, EventType
from moduagent.runtime._services.events import EventBuffer, _MAX_PENDING_SERVICE_EVENTS


def test_service_event_handoff_applies_bounded_backpressure() -> None:
    async def scenario() -> None:
        buffer = EventBuffer()
        for sequence in range(_MAX_PENDING_SERVICE_EVENTS):
            await buffer.enqueue(
                AgentEvent(
                    EventType.MODEL_DELTA,
                    "bounded-run",
                    {"delta": str(sequence)},
                )
            )

        blocked = asyncio.create_task(
            buffer.enqueue(
                AgentEvent(
                    EventType.MODEL_DELTA,
                    "bounded-run",
                    {"delta": "overflow"},
                )
            )
        )
        await asyncio.sleep(0)

        assert blocked.done() is False
        assert len(buffer._pending_events) == _MAX_PENDING_SERVICE_EVENTS

        drained = buffer.drain_events()
        await asyncio.wait_for(blocked, timeout=0.1)

        assert len(drained) == _MAX_PENDING_SERVICE_EVENTS
        assert len(buffer._pending_events) == 1
        assert buffer._pending_events[0].data["delta"] == "overflow"

    asyncio.run(scenario())
