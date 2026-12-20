"""Per-run event buffering and public tool projections."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from moduagent.errors import ExecutionInvariantError
from moduagent.execution.base import EngineContext
from moduagent.runtime._event_dispatcher import EventDispatcher
from moduagent.runtime.events import AgentEvent, EventType
from moduagent.skills.tools import SKILL_RESOURCE_TOOL_NAMES
from moduagent.tools import ToolErrorType, ToolResult, fingerprint_tool_arguments


_MAX_PENDING_SERVICE_EVENTS = 256


@dataclass(slots=True)
class EventBuffer:
    """Bounded handoff to the engine driver. Keep related events in sequence."""

    _pending_events: list[AgentEvent] = field(default_factory=list, init=False)
    _pending_after_events: list[AgentEvent] = field(default_factory=list, init=False)
    _pending_event_signal: asyncio.Event = field(default_factory=asyncio.Event)
    _pending_event_capacity: asyncio.Event = field(default_factory=asyncio.Event)

    def drain_events(self) -> tuple[AgentEvent, ...]:
        """Return service-owned events waiting to enter the public stream."""

        if not self._pending_events:
            return ()
        pending_sequences = {event.sequence for event in self._pending_events}
        related_after = [
            event
            for event in self._pending_after_events
            if event.sequence - 1 in pending_sequences
        ]
        events = tuple(
            sorted(
                (*self._pending_events, *related_after),
                key=lambda event: event.sequence,
            )
        )
        self._pending_events.clear()
        if related_after:
            related_ids = {event.event_id for event in related_after}
            self._pending_after_events[:] = [
                event
                for event in self._pending_after_events
                if event.event_id not in related_ids
            ]
        if not self._pending_events:
            self._pending_event_signal.clear()
        self._pending_event_capacity.set()
        return events

    async def wait_for_activity(self, pending: asyncio.Future[Any]) -> None:
        """Wake on buffered events or completion without creating a waiter task."""
        if self._pending_events or pending.done():
            return

        def wake(_: asyncio.Future[Any]) -> None:
            self._pending_event_signal.set()

        pending.add_done_callback(wake)
        try:
            while not self._pending_events and not pending.done():
                self._pending_event_signal.clear()
                await self._pending_event_signal.wait()
        finally:
            pending.remove_done_callback(wake)

    async def enqueue(self, event: AgentEvent) -> None:
        while len(self._pending_events) >= _MAX_PENDING_SERVICE_EVENTS:
            self._pending_event_capacity.clear()
            if len(self._pending_events) < _MAX_PENDING_SERVICE_EVENTS:
                self._pending_event_capacity.set()
                break
            await self._pending_event_capacity.wait()
        self._pending_events.append(event)
        self._pending_event_signal.set()

    def drain_after_events(self) -> tuple[AgentEvent, ...]:
        """Return service events ordered after the current Engine event."""

        events = tuple(self._pending_after_events)
        self._pending_after_events.clear()
        return events

    def enqueue_related(self, event: AgentEvent) -> None:
        self._pending_after_events.append(event)


@dataclass(slots=True)
class ServiceEvents:
    """Publish projected service events and hand them off to one stream."""

    dispatcher: EventDispatcher
    buffer: EventBuffer

    async def publish_event(
        self,
        context: EngineContext,
        event: AgentEvent,
    ) -> AgentEvent:
        if event.run_id != context.run.run_id:
            raise ExecutionInvariantError(
                "Execution service event does not match the active run"
            )
        resource_call = self._skill_resource_call(event)
        resource_result: ToolResult | None = None
        if resource_call is not None:
            data: dict[str, Any] = {
                "tool_name": resource_call.name,
                "skill_name": resource_call.arguments.get("skill_name"),
                "path": resource_call.arguments.get("path"),
            }
            if event.type is EventType.TOOL_STARTED:
                data["resource_operation"] = (
                    "read" if resource_call.name.endswith("_read") else "search"
                )
            elif event.type is EventType.TOOL_COMPLETED:
                data["success"] = bool(event.data.get("success", False))
                candidate = event.data.get("result")
                if isinstance(candidate, ToolResult):
                    resource_result = candidate
            event = replace(event, data=data)
        else:
            event = self._project_tool_event(event)
        published = await self.dispatcher.publish(event)
        published = published if isinstance(published, AgentEvent) else event
        if resource_call is not None and event.type is EventType.TOOL_COMPLETED:
            value = (
                resource_result.value
                if resource_result is not None
                and isinstance(resource_result.value, dict)
                else {}
            )
            resource_event = AgentEvent(
                EventType.SKILL_RESOURCE_READ,
                context.run.run_id,
                {
                    "skill_name": resource_call.arguments.get("skill_name"),
                    "path": resource_call.arguments.get("path"),
                    "operation": (
                        "read" if resource_call.name.endswith("_read") else "search"
                    ),
                    "success": bool(event.data.get("success", False)),
                    "digest": value.get("digest"),
                    "truncated": value.get("truncated"),
                    "returned_bytes": value.get("returned_bytes"),
                    "scanned_bytes": value.get("scanned_bytes"),
                },
            )
            resource_published = await self.dispatcher.publish(resource_event)
            self.buffer.enqueue_related(
                resource_published
                if isinstance(resource_published, AgentEvent)
                else resource_event
            )
        return published

    async def defer_event(
        self,
        context: EngineContext,
        event: AgentEvent,
    ) -> None:
        await self.buffer.enqueue(await self.publish_event(context, event))

    @staticmethod
    def _project_tool_event(event: AgentEvent) -> AgentEvent:
        """Remove Tool payloads and arguments before crossing the event boundary."""

        if event.type not in {
            EventType.TOOL_STARTED,
            EventType.TOOL_COMPLETED,
        }:
            return event
        call = event.data.get("tool_call")
        result = event.data.get("result")
        tool_name = event.data.get("tool_name")
        call_id = event.data.get("call_id")
        if call is not None:
            tool_name = getattr(call, "name", tool_name)
            call_id = getattr(call, "id", call_id)

        projected: dict[str, Any] = {"tool_name": str(tool_name or "unknown")}
        if isinstance(call_id, str) and call_id:
            projected["call_id"] = call_id
        step_id = event.data.get("step_id")
        if isinstance(step_id, str) and step_id:
            projected["step_id"] = step_id
        step = event.data.get("step")
        if type(step) is int and step >= 0:
            projected["step"] = step

        if event.type is EventType.TOOL_STARTED:
            arguments = getattr(call, "arguments", None)
            if isinstance(arguments, Mapping):
                try:
                    projected["arguments_fingerprint"] = fingerprint_tool_arguments(
                        arguments
                    )
                except (TypeError, ValueError):
                    pass
            return replace(event, data=projected)

        success = bool(
            event.data.get(
                "success",
                getattr(result, "success", False),
            )
        )
        projected["success"] = success
        attempts = getattr(result, "attempts", None)
        if type(attempts) is int and attempts >= 0:
            projected["attempt"] = attempts
        duration = getattr(result, "duration_seconds", None)
        if isinstance(duration, (int, float)) and duration >= 0:
            projected["duration_seconds"] = float(duration)
        if not success:
            safe_failure = event.data.get("failure")
            if isinstance(safe_failure, Mapping):
                projected["failure"] = {
                    key: value
                    for key, value in safe_failure.items()
                    if key
                    in {
                        "type",
                        "reason",
                        "recovery",
                        "retryable",
                        "call_id",
                        "tool_name",
                        "arguments_fingerprint",
                        "invocation_fingerprint",
                        "message",
                        "failure_id",
                    }
                }
            else:
                error = getattr(result, "error", None)
                error_type = getattr(getattr(error, "type", None), "value", None)
                recovery = getattr(getattr(error, "recovery", None), "value", None)
                failure: dict[str, Any] = {
                    "type": str(error_type or ToolErrorType.EXECUTION_ERROR.value),
                    "reason": str(
                        getattr(error, "reason", None)
                        or error_type
                        or ToolErrorType.EXECUTION_ERROR.value
                    ),
                    "retryable": bool(getattr(error, "retryable", False)),
                }
                if recovery is not None:
                    failure["recovery"] = recovery
                projected["failure"] = failure
        return replace(event, data=projected)

    @staticmethod
    def _skill_resource_call(event: AgentEvent) -> Any | None:
        if event.type not in {
            EventType.TOOL_STARTED,
            EventType.TOOL_COMPLETED,
        }:
            return None
        call = event.data.get("tool_call")
        if call is None or getattr(call, "name", None) not in SKILL_RESOURCE_TOOL_NAMES:
            return None
        return call
