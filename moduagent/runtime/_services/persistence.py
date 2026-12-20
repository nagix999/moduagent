"""Order model and tool reservations, checkpoint writes and notifications."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from moduagent.errors import ExecutionInvariantError
from moduagent.execution.base import DurableBoundary, EngineContext, EngineSnapshot
from moduagent.runtime._checkpoint_writer import CheckpointWriter
from moduagent.runtime._services.events import ServiceEvents
from moduagent.runtime._services.progress import RunProgress
from moduagent.runtime.context import RunContext
from moduagent.runtime.events import AgentEvent, EventType


@dataclass(slots=True)
class PersistenceService:
    writer: CheckpointWriter
    events: ServiceEvents
    progress: RunProgress
    remaining: Callable[[], float]
    persist_messages: Callable[[RunContext], Awaitable[None]]

    @property
    def enabled(self) -> bool:
        return self.writer.store is not None

    async def before_model(self, context: EngineContext) -> None:
        if self.enabled:
            snapshot = self.writer.latest
            if snapshot is None:
                # Automatic Skill selection and LLM Plan creation can invoke a
                # Model before Engine.initialize() has a state to checkpoint.
                # Their reservation itself becomes the empty bootstrap. The
                # coordinator keeps _moduagent_engine_initialized=False until
                # initialization succeeds and persists a real Engine state.
                snapshot = EngineSnapshot(
                    engine_id=str(context.resolved_spec.get("engine_id", "unknown")),
                    state_version=int(context.resolved_spec.get("state_version", 1)),
                    state={},
                )
            # Write the reservation before provider I/O. Reusing the last
            # Engine snapshot is intentional: the provider response has not
            # advanced Engine state yet, while the guard turn already belongs
            # to this run even if the process hard-crashes during the request.
            await self.checkpoint(
                context,
                snapshot,
                boundary=DurableBoundary.BEFORE_MODEL,
            )

    async def before_tools(self, context: EngineContext) -> None:
        if self.enabled:
            # Until a post-outcome Engine checkpoint proves otherwise, an
            # interrupted invocation may have completed outside this process.
            context.run.metadata["_moduagent_resume_safety"] = "manual_required"
            if self.writer.latest is None:
                raise ExecutionInvariantError(
                    "Tool execution requires a durable Engine snapshot"
                )
            # Persist the fail-closed invocation intent before any Tool event
            # or side effect. A failed save aborts the invocation.
            await self.checkpoint(
                context,
                self.writer.latest,
                boundary=DurableBoundary.TOOL_INVOCATION_PENDING,
            )

    async def checkpoint(
        self,
        context: EngineContext,
        snapshot: EngineSnapshot,
        *,
        boundary: DurableBoundary,
    ) -> None:
        if boundary is DurableBoundary.STEP_COMMITTED:
            self.progress.mark_progress(context)
        if not self.enabled:
            return
        saved_event = self.events.dispatcher.reserve(
            AgentEvent(
                EventType.CHECKPOINT_SAVED,
                context.run.run_id,
                {
                    "engine_id": snapshot.engine_id,
                    "state_version": snapshot.state_version,
                    "boundary": boundary.value,
                },
            )
        )
        checkpoint_started = asyncio.get_running_loop().time()
        try:
            await self.writer.write(
                context,
                snapshot,
                boundary=boundary,
                timeout=self.remaining(),
            )
        except BaseException:
            self.events.dispatcher.discard(saved_event)
            raise
        elapsed = max(0.0, asyncio.get_running_loop().time() - checkpoint_started)
        published = await self.events.dispatcher.dispatch_reserved(
            saved_event, duration_seconds=elapsed
        )
        await self.events.buffer.enqueue(published)

    async def checkpoint_safely(
        self,
        context: EngineContext,
        snapshot: EngineSnapshot,
        *,
        boundary: DurableBoundary = DurableBoundary.INTERRUPTED,
    ) -> None:
        """Best-effort checkpoint using an independent failure-path budget."""

        try:
            await self.writer.write(context, snapshot, boundary=boundary, timeout=1.0)
        except Exception:
            # Preserve the original run failure. The writer invalidates its
            # acknowledgement on a failed save, so resume stays disabled.
            return
