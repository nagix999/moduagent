"""Run-scoped storage, event delivery and model invocation contracts."""

from __future__ import annotations

import asyncio

import pytest

from moduagent import (
    Agent,
    AgentConfig,
    EventType,
    InMemoryCheckpointStore,
    Message,
    ModelCapabilities,
    ModelChunk,
    ModelResponse,
    NoopEventSink,
    RetryConfig,
)
from moduagent.errors import ExecutionInvariantError, PersistenceError
from moduagent.execution.base import DurableBoundary, EngineContext, EngineSnapshot
from moduagent.runtime._checkpoint_writer import CheckpointWriter
from moduagent.runtime._event_dispatcher import EventDispatcher
from moduagent.runtime._services.events import EventBuffer, ServiceEvents
from moduagent.runtime._services.persistence import PersistenceService
from moduagent.runtime._services.progress import RunProgress
from moduagent.runtime.context import RunContext, RunRequest
from moduagent.runtime.events import AgentEvent, EventPublisher


def open_run(dispatcher: EventDispatcher, run_id: str) -> RunContext:
    run = RunContext(run_id, RunRequest("Q", run_id), [Message.user("Q")])
    publisher = EventPublisher(run_id=run_id, session_id=run_id, engine_id="standard")
    dispatcher.open_run(run, publisher)
    return run


def test_event_ids_and_cleanup_are_isolated_between_active_runs() -> None:
    async def scenario() -> None:
        dispatcher = EventDispatcher(NoopEventSink())
        first = open_run(dispatcher, "first")
        second = open_run(dispatcher, "second")
        event = AgentEvent(EventType.MODEL_STARTED, first.run_id, {})
        reserved = dispatcher.reserve(event)
        with pytest.raises(ExecutionInvariantError):
            open_run(dispatcher, first.run_id)
        other = await dispatcher.publish(
            AgentEvent(
                EventType.MODEL_STARTED, second.run_id, {}, event_id=event.event_id
            )
        )
        assert other.sequence == reserved.sequence == 1
        await dispatcher.close_run(first.run_id)
        with pytest.raises(ExecutionInvariantError):
            await dispatcher.dispatch_reserved(reserved)
        assert await dispatcher.publish_engine_event(other) == other
        last = await dispatcher.publish(AgentEvent(EventType.MODEL_COMPLETED, "second"))
        assert last.sequence == 2
        await dispatcher.close_run(second.run_id)

    asyncio.run(scenario())


def test_checkpoint_notification_waits_for_ack_and_is_discarded_on_failure() -> None:
    class BlockedStore(InMemoryCheckpointStore):
        async def save_snapshot(self, snapshot):
            started.set()
            await release.wait()
            raise OSError("offline")

    async def scenario() -> None:
        dispatcher = EventDispatcher(NoopEventSink())
        run = open_run(dispatcher, "save")
        context = EngineContext(run, AgentConfig("agent", "answer"))
        buffer = EventBuffer()
        writer = CheckpointWriter(BlockedStore(), None)

        async def no_append(run):
            raise AssertionError("a checkpoint must not append conversation history")

        service = PersistenceService(
            writer=writer,
            events=ServiceEvents(dispatcher, buffer),
            progress=RunProgress(),
            remaining=lambda: 3.0,
            persist_messages=no_append,
        )
        task = asyncio.create_task(
            service.checkpoint(
                context,
                EngineSnapshot("standard", 1, {}),
                boundary=DurableBoundary.INITIALIZED,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        assert not buffer.drain_events()
        release.set()
        with pytest.raises(PersistenceError):
            await task
        assert not writer.can_resume(run)
        assert not buffer.drain_events()
        assert not dispatcher._active["save"].reserved
        assert not dispatcher._active["save"].published
        await dispatcher.close_run("save")

    started = asyncio.Event()
    release = asyncio.Event()
    asyncio.run(scenario())


@pytest.mark.parametrize("streaming", [False, True])
def test_transport_retries_share_one_budget_and_event_sequence(streaming: bool) -> None:
    class RetryOnce:
        capabilities = ModelCapabilities(streaming=streaming)
        attempts = 0

        async def complete(self, request):
            self.attempts += 1
            if self.attempts == 1:
                raise ConnectionError("retry before first chunk")
            return ModelResponse(Message.assistant("accepted"))

        async def stream(self, request):
            assert streaming
            response = await self.complete(request)
            yield ModelChunk(delta="accepted")
            yield ModelChunk(response=response)

    async def scenario() -> None:
        model = RetryOnce()
        agent = Agent.create(
            model=model,
            instructions="answer",
            retry=RetryConfig(max_attempts=2, initial_delay=0),
        )
        events = [event async for event in agent.stream_all("Q")]
        attempts = [e.data for e in events if e.type is EventType.MODEL_STARTED]
        assert [item["model_turn"] for item in attempts] == [1, 2]
        assert [item["streaming"] for item in attempts] == [streaming, streaming]
        assert sum(e.type is EventType.RETRY for e in events) == 1
        assert sum(e.type is EventType.MODEL_COMPLETED for e in events) == 1
        assert events[-1].data["result"].output == "accepted"
        assert model.attempts == 2

    asyncio.run(scenario())


def test_transport_failure_after_buffered_delta_cannot_restart_stream() -> None:
    class Interrupted:
        capabilities = ModelCapabilities()
        calls = 0

        async def stream(self, request):
            self.calls += 1
            yield ModelChunk(delta="unconfirmed")
            raise ConnectionError("stream interrupted")

        async def complete(self, request):
            raise AssertionError("a broken stream must not fall back to complete")

    async def scenario() -> None:
        model = Interrupted()
        agent = Agent.create(
            model=model,
            instructions="answer",
            retry=RetryConfig(max_attempts=3, initial_delay=0),
        )
        events = [event async for event in agent.stream("Q")]
        assert [event.type for event in events] == [EventType.RUN_FAILED]
        assert events[0].data["result"].error_summary["retryable"] is False
        assert model.calls == 1

    asyncio.run(scenario())
