"""Compose per-run services behind the engine-facing ExecutionServices contract."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import InitVar, dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from moduagent.errors import ExecutionInvariantError
from moduagent.execution.base import (
    DurableBoundary,
    EngineContext,
    EngineSnapshot,
    ExecutionBudget,
    FinalizationResult,
)
from moduagent.messages import Message, MessageRole, ToolCall
from moduagent.models import ModelChunk, ModelClient, ModelRequest, ModelResponse
from moduagent.persistence import CheckpointStore, RedisCheckpointStore
from moduagent.runtime._checkpoint_writer import CheckpointWriter
from moduagent.runtime._services.diagnostics import FailureRecorder
from moduagent.runtime._services.events import EventBuffer, ServiceEvents
from moduagent.runtime._services.finalization import FinalizationService
from moduagent.runtime._services.memory import (
    MemoryService,
    memory_phase,
    normalize_skill_resource_messages,
)
from moduagent.runtime._services.models import ModelService
from moduagent.runtime._services.persistence import PersistenceService
from moduagent.runtime._services.progress import RunProgress
from moduagent.runtime._services.tools import ToolService
from moduagent.runtime.events import AgentEvent, EventType, EventVisibility
from moduagent.tools import (
    ToolBatchOutcome,
    ToolRepairConstraint,
    ToolResult,
    ToolSchema,
)

if TYPE_CHECKING:
    from moduagent.runtime.coordinator import AgentRuntime


@dataclass(slots=True, repr=False)
class RuntimeServices:
    """One run's service graph. Engines only need the ExecutionServices protocol."""

    owns_initial_checkpoint = True

    runtime: InitVar[AgentRuntime]
    deadline: float
    event_identity: InitVar[Mapping[str, Any]]
    fingerprint: InitVar[str | None]
    run_store: InitVar[CheckpointStore | None]
    failures: FailureRecorder = field(init=False)
    _bound_context: EngineContext | None = field(default=None, init=False)
    _remaining: Callable[[], float] = field(init=False)
    progress: RunProgress = field(init=False)
    events: ServiceEvents = field(init=False)
    memory: MemoryService = field(init=False)
    persistence: PersistenceService = field(init=False)
    models: ModelService = field(init=False)
    tools: ToolService = field(init=False)
    finalization: FinalizationService = field(init=False)

    def __post_init__(
        self,
        runtime: AgentRuntime,
        event_identity: Mapping[str, Any],
        fingerprint: str | None,
        run_store: CheckpointStore | None,
    ) -> None:
        self.progress = RunProgress(main_model_only=runtime._legacy_direct)
        self._remaining = partial(runtime._remaining, self.deadline)
        self.events = ServiceEvents(runtime._dispatcher, EventBuffer())
        self.failures = FailureRecorder(runtime.diagnostic_reporter)
        self.memory = runtime._memory
        writer = CheckpointWriter(store=run_store, fingerprint=fingerprint)
        lease = None
        if isinstance(run_store, RedisCheckpointStore):
            lease = run_store._run_lease
        self.persistence = PersistenceService(
            writer=writer,
            events=self.events,
            progress=self.progress,
            remaining=self._remaining,
            persist_messages=partial(
                runtime._persist_pending_messages, deadline=self.deadline, lease=lease
            ),
        )
        self.models = ModelService(
            model=runtime.model,
            remaining=self._remaining,
            progress=self.progress,
            persistence=self.persistence,
            failures=self.failures,
            events=self.events,
        )
        self.tools = ToolService(
            executor=runtime.tool_executor,
            lease=lease,
            schemas=runtime._tool_schemas,
            record_trace=runtime._record_tool_trace,
            identity=event_identity,
            resource_tokens=runtime._resource_tokens,
            skill_runtime=runtime.skill_runtime,
            remaining=self._remaining,
            progress=self.progress,
            persistence=self.persistence,
            failures=self.failures,
            events=self.events,
        )
        self.finalization = FinalizationService(
            codec=runtime.output_codec,
            models=self.models,
            events=self.events,
            persist_messages=self.persistence.persist_messages,
        )

    @property
    def checkpoints(self) -> CheckpointWriter:
        return self.persistence.writer

    def bind(self, context: EngineContext) -> None:
        """Bind this per-run service bundle as the auxiliary ModelGateway."""

        if self._bound_context is not None and self._bound_context is not context:
            raise ExecutionInvariantError("RuntimeServices cannot be rebound")
        self._bound_context = context
        self.progress.bind(context)
        if not self.progress.main_model_only:
            context.run.model_gateway = self

    def restore_engine_snapshot(self, snapshot: EngineSnapshot) -> None:
        """Restore the last durable Engine envelope for write-ahead updates."""

        if not isinstance(snapshot, EngineSnapshot):
            raise TypeError("snapshot must be an EngineSnapshot")
        self.checkpoints.restore(snapshot)

    @property
    def checkpointing_enabled(self) -> bool:
        """Whether Engine checkpoints have a durable destination for this run."""

        return self.persistence.enabled

    async def complete(
        self,
        model: ModelClient,
        request: ModelRequest,
        *,
        phase: str,
    ) -> ModelResponse:
        """Run an auxiliary model call through the common provider boundary."""

        context = self._bound_context
        if context is None:
            raise ExecutionInvariantError("ModelGateway is not bound to a run")
        return await self.models.complete(context, model, request, phase=phase)

    async def prepare_auxiliary_model_request(
        self,
        request: ModelRequest,
        *,
        model: ModelClient,
        phase: str,
        skill_phase: str | None,
        protected_from: int,
    ) -> ModelRequest:
        """Apply the run's Memory and Skill view to planner-style requests."""

        context = self._bound_context
        if context is None:
            raise ExecutionInvariantError("ModelGateway is not bound to a run")
        request = self.memory.with_model_options(
            context, request, use_defaults=model is self.models.model
        )
        return await self.prepare_model_request(
            context,
            request,
            phase=phase,
            skill_phase=skill_phase,
            protected_from=protected_from,
        )

    def budget(self, context: EngineContext) -> ExecutionBudget:
        return ExecutionBudget.from_config(context.config)

    def remaining_seconds(self, context: EngineContext) -> float:
        return self._remaining()

    def tool_schemas(
        self,
        context: EngineContext,
        names: frozenset[str] | None = None,
    ) -> tuple[ToolSchema, ...]:
        return self.tools.tool_schemas(context, names)

    def output_schema(self, context: EngineContext) -> Mapping[str, Any] | None:
        return self.finalization.output_schema(context)

    def decode_output(self, context: EngineContext, response: ModelResponse) -> Any:
        return self.finalization.decode_output(context, response)

    async def prepare_model_request(
        self,
        context: EngineContext,
        request: ModelRequest,
        *,
        phase: str,
        skill_phase: str | None,
        protected_from: int | None = None,
    ) -> ModelRequest:
        normalize_skill_resource_messages(context.run)
        if context.run.restored_context:
            # Keep application data at user privilege and away from tool pairs.
            messages = list(request.messages)
            index = next(
                (i for i, m in enumerate(messages) if m.role is not MessageRole.SYSTEM),
                len(messages),
            )
            messages.insert(
                index,
                Message.user(
                    context.run.restored_context,
                    metadata={"moduagent.ephemeral": True},
                ),
            )
            request = replace(request, messages=tuple(messages))
            if protected_from is None or protected_from > index:
                protected_from = index
        prepared, memory_event = await self.memory.prepare(
            context.run,
            request,
            phase=memory_phase(phase),
            deadline=self.deadline,
            skill_phase=skill_phase,
            protected_from=protected_from,
        )
        if memory_event is not None:
            await self.events.defer_event(context, memory_event)
        return prepared

    async def request_model(
        self,
        context: EngineContext,
        request: ModelRequest,
        *,
        phase: str,
    ) -> ModelResponse:
        return await self.models.request_model(context, request, phase=phase)

    @staticmethod
    def _require_publication_support(context: EngineContext) -> None:
        if context.result_contract.outcome_only:
            raise ExecutionInvariantError(
                "outcome-only engines must return a single outcome"
            )

    def stream_model(
        self,
        context: EngineContext,
        request: ModelRequest,
        *,
        phase: str,
        delta_event_type: EventType | None = EventType.MODEL_DELTA,
        delta_visibility: EventVisibility = EventVisibility.PUBLIC,
        delta_data: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[ModelChunk]:
        self._require_publication_support(context)
        return self.models.stream_model(
            context,
            request,
            phase=phase,
            delta_event_type=delta_event_type,
            delta_visibility=delta_visibility,
            delta_data=delta_data,
        )

    async def preflight_tools(
        self, context: EngineContext, calls: tuple[ToolCall, ...], **options: Any
    ) -> tuple[ToolCall, ...]:
        return await self.tools.preflight_tools(context, calls, **options)

    async def execute_tool_batch(
        self,
        context: EngineContext,
        calls: tuple[ToolCall, ...],
        *,
        allowed_tools: frozenset[str] | None,
        repair_constraint: ToolRepairConstraint | None,
    ) -> ToolBatchOutcome:
        return await self.tools.execute_tool_batch(
            context,
            calls,
            allowed_tools=allowed_tools,
            repair_constraint=repair_constraint,
        )

    async def record_tool_result(
        self, context: EngineContext, call: ToolCall, result: ToolResult
    ) -> None:
        await self.tools.record_tool_result(context, call, result)

    async def finalize(
        self,
        context: EngineContext,
        request: ModelRequest,
        *,
        phase: str,
    ) -> FinalizationResult:
        self._require_publication_support(context)
        return await self.finalization.finalize(context, request, phase=phase)

    async def persist_finalization(
        self,
        context: EngineContext,
        finalized: FinalizationResult,
    ) -> FinalizationResult:
        self._require_publication_support(context)
        return await self.finalization.persist_finalization(context, finalized)

    async def emit_finalization(
        self,
        context: EngineContext,
        finalized: FinalizationResult,
        *,
        phase: str,
    ) -> None:
        self._require_publication_support(context)
        await self.finalization.emit_finalization(context, finalized, phase=phase)

    async def checkpoint(
        self,
        context: EngineContext,
        snapshot: EngineSnapshot,
        *,
        boundary: DurableBoundary,
    ) -> None:
        await self.persistence.checkpoint(context, snapshot, boundary=boundary)

    async def checkpoint_safely(
        self,
        context: EngineContext,
        snapshot: EngineSnapshot,
        *,
        boundary: DurableBoundary = DurableBoundary.INTERRUPTED,
    ) -> None:
        await self.persistence.checkpoint_safely(context, snapshot, boundary=boundary)

    async def publish_event(
        self, context: EngineContext, event: AgentEvent
    ) -> AgentEvent:
        self._require_publication_support(context)
        return await self.events.publish_event(context, event)

    async def defer_event(self, context: EngineContext, event: AgentEvent) -> None:
        self._require_publication_support(context)
        # Direct answers are already checkpointed and promoted at this point.
        # As with staged finalization, do not stream before history acknowledges.
        if (
            event.type is EventType.MODEL_DELTA
            and event.visibility is EventVisibility.PUBLIC
            and context.run.new_messages
        ):
            await self.persistence.persist_messages(context.run)
        await self.events.defer_event(context, event)


__all__ = ["RuntimeServices"]
