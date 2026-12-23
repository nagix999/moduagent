"""Stamp, route and release events for concurrent runs of a single agent."""

from __future__ import annotations

import asyncio
import copy
import inspect
from dataclasses import dataclass, field, replace
from typing import Any

from moduagent.errors import ExecutionInvariantError
from moduagent.observability import EventSink
from moduagent.observability._background import run_in_daemon_thread
from moduagent.observability.sinks import (
    _event_sink_is_noop,
    _event_sink_requires_coordinator_copy,
)
from moduagent.runtime.context import RunContext
from moduagent.runtime.events import (
    AgentEvent,
    EventPublisher,
    EventType,
    EventVisibility,
)


TERMINAL_EVENT_TYPES = frozenset(
    {EventType.RUN_COMPLETED, EventType.RUN_FAILED, EventType.RUN_PAUSED}
)
_PUBLIC_STREAM_EVENT_TYPES = frozenset(
    {
        EventType.MODEL_DELTA,
        EventType.FINAL_DELTA,
        *TERMINAL_EVENT_TYPES,
    }
)
_EVENT_SINK_TIMEOUT_SECONDS = 0.25
_EVENT_SINK_MIN_DRAIN_SECONDS = 1.0
_EVENT_SINK_MAX_DRAIN_SECONDS = 15.0
_EVENT_SINK_QUEUE_MAX_SIZE = 1_024


def _consume_task_result(task: asyncio.Task[Any]) -> None:
    """Retrieve a detached observability task result without surfacing it."""

    if task.cancelled():
        return
    try:
        task.exception()
    except BaseException:
        pass


@dataclass(frozen=True, slots=True)
class _PublishedEventStamp:
    """Small compatibility record that never retains an event payload."""

    event_schema_version: int
    visibility: EventVisibility
    session_id: str | None
    engine_id: str | None
    sequence: int
    execution_group_id: str | None
    root_run_id: str | None
    parent_run_id: str | None
    child_run_id: str | None
    delegation_id: str | None
    agent_id: str | None
    agent_version: str | None
    depth: int

    @classmethod
    def from_event(cls, event: AgentEvent) -> "_PublishedEventStamp":
        return cls(
            event_schema_version=event.event_schema_version,
            visibility=event.visibility,
            session_id=event.session_id,
            engine_id=event.engine_id,
            sequence=event.sequence,
            execution_group_id=event.execution_group_id,
            root_run_id=event.root_run_id,
            parent_run_id=event.parent_run_id,
            child_run_id=event.child_run_id,
            delegation_id=event.delegation_id,
            agent_id=event.agent_id,
            agent_version=event.agent_version,
            depth=event.depth,
        )

    def apply(self, event: AgentEvent) -> AgentEvent:
        if (
            event.event_schema_version == self.event_schema_version
            and event.visibility is self.visibility
            and event.session_id == self.session_id
            and event.engine_id == self.engine_id
            and event.sequence == self.sequence
            and event.execution_group_id == self.execution_group_id
            and event.root_run_id == self.root_run_id
            and event.parent_run_id == self.parent_run_id
            and event.child_run_id == self.child_run_id
            and event.delegation_id == self.delegation_id
            and event.agent_id == self.agent_id
            and event.agent_version == self.agent_version
            and event.depth == self.depth
        ):
            return event
        return replace(
            event,
            event_schema_version=self.event_schema_version,
            visibility=self.visibility,
            session_id=self.session_id,
            engine_id=self.engine_id,
            sequence=self.sequence,
            execution_group_id=self.execution_group_id,
            root_run_id=self.root_run_id,
            parent_run_id=self.parent_run_id,
            child_run_id=self.child_run_id,
            delegation_id=self.delegation_id,
            agent_id=self.agent_id,
            agent_version=self.agent_version,
            depth=self.depth,
        )


@dataclass(slots=True)
class _RunEvents:
    """Ownership of queues, reservations and event IDs ends with the run."""

    context: RunContext
    publisher: EventPublisher
    published: dict[str, _PublishedEventStamp] = field(default_factory=dict)
    reserved: dict[str, AgentEvent] = field(default_factory=dict)
    queue: asyncio.Queue[AgentEvent] | None = None
    worker: asyncio.Task[None] | None = None


class EventDispatcher:
    """A run reserves sequence numbers before durable writes and publishes once."""

    def __init__(self, event_sink: EventSink) -> None:
        self.event_sink = event_sink
        self._active: dict[str, _RunEvents] = {}

    def open_run(self, context: RunContext, publisher: EventPublisher) -> None:
        if context.run_id != publisher.run_id:
            raise ExecutionInvariantError("event publisher belongs to another run")
        if context.run_id in self._active:
            raise ExecutionInvariantError("run already has an active event publisher")
        self._active[context.run_id] = _RunEvents(context, publisher)

    def _run(self, run_id: str) -> _RunEvents:
        run = self._active.get(run_id)
        if run is None:
            raise ExecutionInvariantError(
                "event does not belong to an active Coordinator run"
            )
        return run

    async def close_run(self, run_id: str) -> None:
        run = self._active.pop(run_id, None)
        if run is not None and run.worker is not None:
            run.worker.cancel()
            await asyncio.gather(run.worker, return_exceptions=True)

    def discard(self, event: AgentEvent) -> None:
        self._run(event.run_id).reserved.pop(event.event_id, None)

    async def publish_engine_event(self, event: AgentEvent) -> AgentEvent:
        stamp = self._run(event.run_id).published.get(event.event_id)
        if stamp is not None:
            return stamp.apply(event)
        return await self.publish(event)

    async def publish(self, event: AgentEvent) -> AgentEvent:
        """Publish a non-terminal event through the run-scoped envelope."""

        if not isinstance(event, AgentEvent):
            raise TypeError("event must be an AgentEvent")
        if event.type in TERMINAL_EVENT_TYPES:
            raise ExecutionInvariantError("terminal events are owned by RunCoordinator")
        return await self._publish_event(event)

    async def publish_terminal(self, event: AgentEvent) -> AgentEvent:
        """Publish the single terminal event from the Coordinator-owned path."""

        if not isinstance(event, AgentEvent):
            raise TypeError("event must be an AgentEvent")
        if event.type not in TERMINAL_EVENT_TYPES:
            raise ValueError("publish_terminal requires a terminal event")
        return await self._publish_event(event)

    async def publish_related_delegation_event(
        self,
        event: AgentEvent,
    ) -> AgentEvent:
        """Publish coordinator-validated child correlation on a parent run."""

        if not isinstance(event, AgentEvent) or not event.type.value.startswith(
            "delegation_"
        ):
            raise ValueError(
                "related delegation publication requires a lifecycle event"
            )
        return await self._publish_event(
            event,
            allow_related_delegation=True,
        )

    async def _publish_event(
        self,
        event: AgentEvent,
        *,
        allow_related_delegation: bool = False,
    ) -> AgentEvent:
        """Stamp once, isolate sink failures, and return the published object."""

        published = self.reserve(
            event,
            allow_related_delegation=allow_related_delegation,
        )
        return await self.dispatch_reserved(published)

    def reserve(
        self,
        event: AgentEvent,
        *,
        allow_related_delegation: bool = False,
    ) -> AgentEvent:
        """Allocate an event sequence before a related durable write."""

        if not isinstance(event, AgentEvent):
            raise TypeError("event must be an AgentEvent")
        if (
            event.visibility is not EventVisibility.INTERNAL
            and event.type not in _PUBLIC_STREAM_EVENT_TYPES
        ):
            event = replace(event, visibility=EventVisibility.INTERNAL)
        run = self._run(event.run_id)
        if event.event_id in run.reserved or event.event_id in run.published:
            raise ExecutionInvariantError("event identity was already published")
        published = run.publisher.stamp(
            event,
            allow_related_delegation=allow_related_delegation,
        )
        run.context.metadata["_moduagent_event_sequence"] = published.sequence
        run.reserved[published.event_id] = published
        return published

    async def dispatch_reserved(
        self, event: AgentEvent, *, duration_seconds: float | None = None
    ) -> AgentEvent:
        """Dispatch one previously stamped event without advancing its sequence."""

        run = self._run(event.run_id)
        if run.reserved.get(event.event_id) != event:
            raise ExecutionInvariantError("event was not reserved by this Coordinator")
        del run.reserved[event.event_id]
        if duration_seconds is not None:
            event = replace(
                event,
                data={**event.data, "duration_seconds": duration_seconds},
            )
        run.published[event.event_id] = _PublishedEventStamp.from_event(event)
        if _event_sink_is_noop(self.event_sink):
            return event
        queue = run.queue
        if queue is None:
            queue = run.queue = asyncio.Queue(maxsize=_EVENT_SINK_QUEUE_MAX_SIZE)
            run.worker = asyncio.create_task(self._sink_worker(queue))
        # A bounded queue prevents a slow external sink from retaining an
        # unlimited number of large terminal/delta payloads. Backpressure is
        # charged only after a full 1,024-event burst; Noop sinks never enter
        # this path.
        await queue.put(event)
        # Start the ordered worker without charging sink latency to the run.
        await asyncio.sleep(0)
        if event.type in TERMINAL_EVENT_TYPES:
            pending_count = queue.qsize() + 1
            drain_timeout = min(
                _EVENT_SINK_MAX_DRAIN_SECONDS,
                max(
                    _EVENT_SINK_MIN_DRAIN_SECONDS,
                    pending_count * _EVENT_SINK_TIMEOUT_SECONDS + 0.5,
                ),
            )
            try:
                await asyncio.wait_for(
                    queue.join(),
                    timeout=drain_timeout,
                )
            except asyncio.TimeoutError:
                pass
        return event

    async def _sink_worker(
        self,
        queue: asyncio.Queue[AgentEvent],
    ) -> None:
        timed_out = False
        while True:
            event = await queue.get()
            invocation: asyncio.Task[None] | None = None
            try:
                if not timed_out:
                    invocation = asyncio.create_task(self._invoke_event_sink(event))
                    completed, _ = await asyncio.wait(
                        (invocation,),
                        timeout=_EVENT_SINK_TIMEOUT_SECONDS,
                    )
                    if not completed:
                        # ``wait_for`` waits indefinitely when an adapter
                        # suppresses cancellation. Detach after opening the
                        # run-scoped circuit instead.
                        timed_out = True
                        invocation.cancel()
                        invocation.add_done_callback(_consume_task_result)
                    else:
                        await invocation
            except asyncio.CancelledError:
                if invocation is not None and not invocation.done():
                    invocation.cancel()
                    invocation.add_done_callback(_consume_task_result)
                raise
            except Exception:
                # Observability cannot alter execution, including cancellation
                # and timeout behavior.
                pass
            finally:
                queue.task_done()

    async def _invoke_event_sink(self, event: AgentEvent) -> None:
        # Sinks are untrusted observability adapters. Give them an isolated
        # object graph so mutation cannot alter the stream or terminal result.
        sink_event = (
            copy.deepcopy(event)
            if _event_sink_requires_coordinator_copy(self.event_sink)
            else event
        )
        publisher = self.event_sink.publish
        if inspect.iscoroutinefunction(publisher):
            await publisher(sink_event)
            return
        result = await run_in_daemon_thread(publisher, sink_event)
        if inspect.isawaitable(result):
            await result

    def published_event(self, event: AgentEvent) -> AgentEvent:
        """Resolve events emitted by inherited compatibility helpers."""

        stamp = self._run(event.run_id).published.get(event.event_id)
        return event if stamp is None else stamp.apply(event)
