from __future__ import annotations

import asyncio
import json
import math
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import replace
from typing import Any, TypeVar

from moduagent.config import AgentConfig
from moduagent.decision import DecisionPolicy, PlanAndExecutePolicy
from moduagent.decision.planning import ExecutionState
from moduagent.errors import (
    PersistenceError,
    RunInProgressError,
    RunLeaseUnavailableError,
)
from moduagent.execution.base import ExecutionEngine
from moduagent.execution.planning import PlanExecutionEngine
from moduagent.execution.standard import StandardExecutionEngine
from moduagent.memory import ConversationMemoryPolicy, FullConversationMemoryPolicy
from moduagent.messages import FinishReason, Message, MessageRole
from moduagent.models import ModelClient
from moduagent.observability import DiagnosticReporter, EventSink, mask_sensitive
from moduagent.output import OutputCodec
from moduagent.output.validation import ResultContract
from moduagent.persistence import (
    CheckpointStore,
    ConversationStore,
    InMemoryCheckpointStore,
    RedisCheckpointStore,
)
from moduagent.persistence._lease import RedisRunLease
from moduagent.persistence.conversation import append_with_lease
from moduagent.runtime._delegation import run_deadlines
from moduagent.runtime._event_dispatcher import TERMINAL_EVENT_TYPES, EventDispatcher
from moduagent.runtime._services.memory import MemoryService
from moduagent.runtime.context import AgentResult, RunContext, RunRequest
from moduagent.runtime.events import AgentEvent, EventType, EventVisibility
from moduagent.runtime.model_guard import ModelGuardTripped
from moduagent.skills.prompting import is_ephemeral_message
from moduagent.skills.runtime import SkillRuntime
from moduagent.skills.tools import (
    SKILL_READ_TOOL_NAME,
    SKILL_RESOURCE_TOOL_NAMES,
    SKILL_SEARCH_TOOL_NAME,
)
from moduagent.tools import (
    ToolErrorType,
    ToolExecutor,
    ToolResult,
    is_tool_argument_fingerprint,
)


T = TypeVar("T")
_RUN_ID_METADATA_KEY = "moduagent.run_id"
_PUBLIC_FINAL_METADATA_KEY = "moduagent.public_final"
_PERSISTENCE_BATCH_METADATA_KEY = "_moduagent_persistence_batch"
_TOOL_TRACE_METADATA_KEY = "_moduagent_tool_trace"
_PUBLIC_TOOL_TRACE_KEY = "tool_trace"
_TOOL_TRACE_ARGUMENT_BYTES = 4096
_TOOL_TRACE_TEXT_CHARS = 256


class _RuntimeSupport(ABC):
    """Session locking, stream projection, trace and persistence adapters."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        model: ModelClient,
        decision_policy: DecisionPolicy,
        tool_executor: ToolExecutor,
        conversation_store: ConversationStore,
        output_codec: OutputCodec,
        result_contract: ResultContract = ResultContract(),
        event_sink: EventSink,
        diagnostic_reporter: DiagnosticReporter | None = None,
        checkpoint_store: CheckpointStore | None = None,
        conversation_memory_policy: ConversationMemoryPolicy | None = None,
        skill_runtime: SkillRuntime | None = None,
        engine: ExecutionEngine[Any] | None = None,
        resolved_spec: Mapping[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.decision_policy = decision_policy
        self.tool_executor = tool_executor
        self.conversation_store = conversation_store
        self.output_codec = output_codec
        self._result_contract = result_contract
        self.event_sink = event_sink
        self.diagnostic_reporter = diagnostic_reporter
        self.checkpoint_store = checkpoint_store
        self.skill_runtime = skill_runtime
        # Set by the composition layer. Direct AgentRuntime construction keeps
        # the 0.3-compatible unbound checkpoint identity.
        self.agent_spec: Any | None = None
        self.conversation_memory_policy = (
            conversation_memory_policy
            if conversation_memory_policy is not None
            else FullConversationMemoryPolicy()
        )
        strict_plan = bool(
            getattr(decision_policy, "strict_plan_execution", False)
            or getattr(decision_policy, "strict_execution", False)
        )
        if strict_plan and config.finalization_mode == "disabled":
            raise ValueError(
                "strict Plan-and-Execute requires finalization_mode to be enabled"
            )
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._session_lock_users: dict[str, int] = {}
        self._dispatcher = EventDispatcher(self.event_sink)

        if engine is None:
            # Direct 0.3 callers can provide structural Plan policy adapters.
            use_plan = (
                strict_plan
                if resolved_spec is None
                else isinstance(decision_policy, PlanAndExecutePolicy)
            )
            engine = (
                PlanExecutionEngine(decision_policy)
                if use_plan
                else StandardExecutionEngine(decision_policy)
            )
        if not isinstance(engine, ExecutionEngine):
            raise TypeError("engine must implement ExecutionEngine")
        self.engine = engine
        spec = dict(resolved_spec or {})
        configured_engine = spec.get("engine_id")
        if configured_engine not in (None, engine.engine_id):
            raise ValueError("resolved_spec engine_id does not match engine")
        spec["engine_id"] = engine.engine_id
        spec.setdefault("state_version", engine.state_version)
        spec.setdefault("retain_terminal_checkpoint", engine.retain_terminal_checkpoint)
        self.resolved_spec = spec

    @property
    def result_contract(self) -> ResultContract:
        return self._result_contract

    @abstractmethod
    def _run(
        self,
        request: RunRequest,
        *,
        stream_model: bool,
        run_id: str,
        admission_error: Exception | None,
        run_started_at: float,
        run_store: CheckpointStore | None,
    ) -> AsyncGenerator[AgentEvent, None]: ...

    async def execute(self, request: RunRequest) -> AgentResult:
        result: AgentResult | None = None
        async for event in self._events(request, stream_model=False):
            if event.type in TERMINAL_EVENT_TYPES:
                candidate = event.data.get("result")
                if isinstance(candidate, AgentResult):
                    result = candidate
        if result is None:
            raise RuntimeError("agent run ended without a terminal result")
        return result

    async def stream(
        self,
        request: RunRequest,
        *,
        include_internal: bool | None = None,
    ) -> AsyncIterator[AgentEvent]:
        include_internal = (
            self.config.stream_visibility == "all"
            if include_internal is None
            else include_internal
        )
        iterator = self._events(request, stream_model=True)
        try:
            async for event in iterator:
                if include_internal:
                    yield event
                elif event.visibility is EventVisibility.PUBLIC:
                    yield self._public_stream_event(event)
        finally:
            await iterator.aclose()

    @staticmethod
    def _public_stream_event(event: AgentEvent) -> AgentEvent:
        """Project terminal events without internal prompts or Tool transcripts."""

        if event.type in {EventType.MODEL_DELTA, EventType.FINAL_DELTA}:
            data = {"delta": str(event.data.get("delta", ""))}
            phase = event.data.get("phase")
            if isinstance(phase, str) and phase:
                data["phase"] = phase
            return replace(event, data=data)
        if event.type not in TERMINAL_EVENT_TYPES:
            return event
        result = event.data.get("result")
        if not isinstance(result, AgentResult):
            return event

        last_user_index = next(
            (
                index
                for index in range(len(result.messages) - 1, -1, -1)
                if result.messages[index].role is MessageRole.USER
            ),
            None,
        )
        last_user = (
            None if last_user_index is None else result.messages[last_user_index]
        )
        last_assistant = (
            None
            if last_user_index is None
            else next(
                (
                    message
                    for message in reversed(result.messages[last_user_index + 1 :])
                    if message.role is MessageRole.ASSISTANT
                    and not message.tool_calls
                    and message.tool_call_id is None
                ),
                None,
            )
        )
        messages = tuple(
            replace(message, metadata={})
            for message in (last_user, last_assistant)
            if message is not None
        )
        public_metadata = {
            key: value
            for key, value in result.metadata.items()
            if key
            in {
                "agent",
                "plan_usage",
                "skill_usage",
                "error_summary",
                "recovery_action",
            }
        }
        if event.type is EventType.RUN_PAUSED:
            public_metadata["approval_id"] = result.approval_id
            public_metadata["run_usage"] = dict(result.run_usage)
        projected = replace(
            result,
            messages=messages,
            metadata=public_metadata,
        )
        return replace(event, data={"result": projected})

    async def _events(
        self, request: RunRequest, *, stream_model: bool
    ) -> AsyncIterator[AgentEvent]:
        session_id = request.session_id
        loop = asyncio.get_running_loop()
        accepted_at = loop.time()
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        self._session_lock_users[session_id] = (
            self._session_lock_users.get(session_id, 0) + 1
        )
        acquired = False
        claimed = False
        store = self.checkpoint_store
        run_id = request.resume_run_id or request.assigned_run_id or uuid.uuid4().hex
        error = None
        lease = None
        try:
            try:
                deadline, _ = run_deadlines(
                    request,
                    started_at=accepted_at,
                    timeout=self.config.limits.timeout_seconds,
                )
                await self._within(deadline, lock.acquire)
                acquired = True
                if isinstance(store, RedisCheckpointStore):
                    store = store._for_run(run_id, session_id)
                    lease = store._run_lease
                    if lease is not None:
                        await self._within(deadline, lambda: lease.acquire(deadline))
            except (
                asyncio.TimeoutError,
                RunInProgressError,
                RunLeaseUnavailableError,
            ) as exc:
                error = exc
            if acquired and isinstance(store, InMemoryCheckpointStore):
                if run_id in store._active_runs:
                    error = RunInProgressError("another owner is running")
                else:
                    store._active_runs.add(run_id)
                    claimed = True

            iterator = self._run(
                request,
                stream_model=stream_model,
                # Failed admission must not interfere with an active publisher.
                run_id=run_id if error is None else uuid.uuid4().hex,
                admission_error=error,
                run_started_at=accepted_at,
                run_store=store if error is None else None,
            )
            try:
                async for event in iterator:
                    yield event
            finally:
                await iterator.aclose()
        finally:
            if claimed:
                store._active_runs.discard(run_id)
            if acquired:
                lock.release()
            users = self._session_lock_users.get(session_id, 1) - 1
            if users <= 0:
                self._session_lock_users.pop(session_id, None)
                if self._session_locks.get(session_id) is lock:
                    self._session_locks.pop(session_id, None)
            else:
                self._session_lock_users[session_id] = users
            if lease is not None:
                await lease.close()

    @classmethod
    def _normalized_execution_failure(
        cls,
        raw: Any,
    ) -> dict[str, Any] | None:
        if not isinstance(raw, Mapping):
            return None
        normalized: dict[str, Any] = {}
        short_text_fields = {
            "step_id",
            "call_id",
            "tool_name",
            "error_type",
            "reason",
            "recovery",
        }
        message_fields = {
            "feedback",
            "fallback_reason",
            "terminal_reason",
            "message",
        }
        for key in short_text_fields:
            value = raw.get(key)
            if value is not None:
                normalized[key] = cls._tool_trace_text(value)
        for key in message_fields:
            value = raw.get(key)
            if value is not None:
                text = str(value)
                normalized[key] = text if len(text) <= 512 else f"{text[:509]}..."
        for key in ("retryable", "repair_safe"):
            if key in raw:
                normalized[key] = bool(raw[key])
        for key in (
            "failure_count",
            "success_count",
            "result_count",
            "repair_attempts",
        ):
            if key in raw:
                try:
                    count = int(raw[key])
                except (TypeError, ValueError, OverflowError):
                    count = 0
                normalized[key] = min(max(count, 0), 1_000_000)
        return normalized or None

    def _record_tool_trace(
        self,
        context: RunContext,
        call: Any,
        result: ToolResult,
    ) -> None:
        """Persist a bounded, sanitized business-Tool audit summary."""

        if (
            self.config.tool_trace_mode == "off"
            or call.name in SKILL_RESOURCE_TOOL_NAMES
        ):
            return

        trace = self._normalized_tool_trace(
            context.metadata.get(_TOOL_TRACE_METADATA_KEY)
        )
        # Successful business calls are already bounded by max_tool_calls. Keep
        # the same bound for terminal protocol rejections as well.
        if len(trace) >= self._tool_trace_limit:
            context.metadata[_TOOL_TRACE_METADATA_KEY] = trace
            return

        state = context.execution_state
        step_id = state.current_step_id if isinstance(state, ExecutionState) else None
        error = result.error
        recovery = getattr(error, "recovery", None) if error is not None else None
        entry: dict[str, Any] = {
            "step_id": step_id,
            "call_id": str(call.id),
            "tool_name": str(call.name),
            "success": bool(result.success),
            "attempts": int(result.attempts),
            "duration_seconds": float(result.duration_seconds),
            "error": (
                None
                if error is None
                else {
                    "type": error.type.value,
                    "retryable": bool(error.retryable),
                    **(
                        {"reason": str(error.reason)}
                        if getattr(error, "reason", None)
                        else {}
                    ),
                    **(
                        {"recovery": str(getattr(recovery, "value", recovery))}
                        if recovery is not None
                        else {}
                    ),
                }
            ),
        }
        pending_failure = getattr(state, "pending_tool_failure", None)
        if isinstance(pending_failure, Mapping):
            recovery_of_call_id = pending_failure.get("call_id")
            if recovery_of_call_id:
                entry["recovery_of_call_id"] = str(recovery_of_call_id)
        if self.config.tool_trace_mode == "arguments":
            invocation_arguments = getattr(result, "invocation_arguments", None)
            entry["arguments"] = (
                invocation_arguments
                if isinstance(invocation_arguments, Mapping)
                else call.arguments
            )
            entry["arguments_source"] = (
                "validated"
                if isinstance(invocation_arguments, Mapping)
                else "requested"
            )
        sanitized = self._sanitize_tool_trace_entry(entry)
        if sanitized is not None:
            trace.append(sanitized)
        context.metadata[_TOOL_TRACE_METADATA_KEY] = trace

    @property
    def _tool_trace_limit(self) -> int:
        return max(1, self.config.limits.max_tool_calls)

    @staticmethod
    def _tool_trace_text(value: Any) -> str:
        try:
            text = str(value)
        except Exception:
            text = type(value).__name__
        if len(text) <= _TOOL_TRACE_TEXT_CHARS:
            return text
        return f"{text[: _TOOL_TRACE_TEXT_CHARS - 3]}..."

    def _sanitize_tool_trace_arguments(
        self,
        arguments: Mapping[str, Any],
    ) -> Any:
        try:
            masked = mask_sensitive(dict(arguments))
            serialized = json.dumps(
                masked,
                ensure_ascii=False,
                default=str,
                separators=(",", ":"),
            )
        except Exception:
            return {"_unavailable": True}
        size_bytes = len(serialized.encode("utf-8"))
        if size_bytes > _TOOL_TRACE_ARGUMENT_BYTES:
            return {
                "_truncated": True,
                "size_bytes": size_bytes,
            }
        return json.loads(serialized)

    def _sanitize_tool_trace_entry(
        self,
        raw_entry: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        if self.config.tool_trace_mode == "off":
            return None
        try:
            attempts = int(raw_entry.get("attempts", 0))
        except (TypeError, ValueError, OverflowError):
            attempts = 0
        attempts = min(max(attempts, 0), 1_000_000)
        try:
            duration = float(raw_entry.get("duration_seconds", 0.0))
        except (TypeError, ValueError, OverflowError):
            duration = 0.0
        if not math.isfinite(duration) or duration < 0:
            duration = 0.0

        raw_error = raw_entry.get("error")
        error = None
        if isinstance(raw_error, Mapping):
            error = {
                "type": self._tool_trace_text(
                    raw_error.get("type", ToolErrorType.EXECUTION_ERROR.value)
                ),
                "retryable": bool(raw_error.get("retryable", False)),
            }
            if raw_error.get("reason"):
                error["reason"] = self._tool_trace_text(raw_error["reason"])
            if raw_error.get("recovery"):
                error["recovery"] = self._tool_trace_text(raw_error["recovery"])
        raw_step_id = raw_entry.get("step_id")
        entry: dict[str, Any] = {
            "step_id": (
                None if raw_step_id is None else self._tool_trace_text(raw_step_id)
            ),
            "call_id": self._tool_trace_text(raw_entry.get("call_id", "")),
            "tool_name": self._tool_trace_text(raw_entry.get("tool_name", "")),
            "success": bool(raw_entry.get("success", False)),
            "attempts": attempts,
            "duration_seconds": duration,
            "error": error,
        }
        if raw_entry.get("recovery_of_call_id"):
            entry["recovery_of_call_id"] = self._tool_trace_text(
                raw_entry["recovery_of_call_id"]
            )
        raw_fingerprint = raw_entry.get("arguments_fingerprint")
        if is_tool_argument_fingerprint(raw_fingerprint):
            entry["arguments_fingerprint"] = raw_fingerprint
        if self.config.tool_trace_mode == "arguments":
            raw_arguments = raw_entry.get("arguments")
            if isinstance(raw_arguments, Mapping):
                entry["arguments"] = self._sanitize_tool_trace_arguments(raw_arguments)
                entry["arguments_source"] = (
                    "validated"
                    if raw_entry.get("arguments_source") == "validated"
                    else "requested"
                )
        return entry

    def _normalized_tool_trace(self, raw_trace: Any) -> list[dict[str, Any]]:
        if self.config.tool_trace_mode == "off" or not isinstance(raw_trace, list):
            return []
        normalized: list[dict[str, Any]] = []
        for raw_entry in raw_trace:
            if len(normalized) >= self._tool_trace_limit:
                break
            if not isinstance(raw_entry, Mapping):
                continue
            entry = self._sanitize_tool_trace_entry(raw_entry)
            if entry is not None:
                normalized.append(entry)
        return normalized

    def _normalize_context_tool_trace(self, context: RunContext) -> None:
        context.metadata.pop(_PUBLIC_TOOL_TRACE_KEY, None)
        trace = self._normalized_tool_trace(
            context.metadata.get(_TOOL_TRACE_METADATA_KEY)
        )
        if trace:
            context.metadata[_TOOL_TRACE_METADATA_KEY] = trace
        else:
            context.metadata.pop(_TOOL_TRACE_METADATA_KEY, None)

    async def _skill_events(
        self,
        context: RunContext,
        deadline: float,
        *,
        resumed: bool,
    ) -> AsyncIterator[AgentEvent]:
        skills_requested = context.request.skill_mode != "disabled" or bool(
            context.skill_state.active_skills
        )
        if not skills_requested:
            return
        if self.skill_runtime is None:
            raise RuntimeError(
                "this run requests Skills but the Agent has no skill_registry"
            )

        discovered = AgentEvent(
            EventType.SKILLS_DISCOVERED,
            context.run_id,
            {
                "count": len(self.skill_runtime.registry),
                "catalog_digest": self.skill_runtime.registry.catalog_digest,
            },
        )
        await self._dispatcher.publish(discovered)
        yield discovered

        try:
            restored = resumed and bool(context.skill_state.catalog_digest)
            if restored:
                report = await self._within(
                    deadline,
                    lambda: self.skill_runtime.arestore(context),
                )
            else:
                started = AgentEvent(
                    EventType.SKILL_SELECTION_STARTED,
                    context.run_id,
                    {
                        "mode": context.request.skill_mode,
                        "requested": list(context.request.requested_skills),
                        "resumed": resumed,
                    },
                )
                await self._dispatcher.publish(started)
                yield started
                business_tools = tuple(
                    tool.name
                    for tool in self.tool_executor.registry
                    if tool.name not in SKILL_RESOURCE_TOOL_NAMES
                )
                report = await self._within(
                    deadline,
                    lambda: self.skill_runtime.activate(
                        context,
                        available_tools=business_tools,
                    ),
                )
                completed = AgentEvent(
                    EventType.SKILL_SELECTION_COMPLETED,
                    context.run_id,
                    {
                        "mode": context.request.skill_mode,
                        "selected": list(report.selected),
                        "catalog_tokens": report.catalog_tokens,
                        "instruction_tokens": report.instruction_tokens,
                        "usage": report.usage,
                    },
                )
                await self._dispatcher.publish(completed)
                yield completed
        except (
            asyncio.TimeoutError,
            asyncio.CancelledError,
            ModelGuardTripped,
        ):
            raise
        except Exception as exc:
            from moduagent.errors import SkillError as FrameworkSkillError
            from moduagent.skills.errors import (
                SkillDigestMismatchError,
                SkillLimitError,
                SkillNotFoundError,
                SkillSelectionError,
            )

            safe_error = (
                str(exc)
                if isinstance(
                    exc,
                    (
                        SkillDigestMismatchError,
                        SkillLimitError,
                        SkillNotFoundError,
                    ),
                )
                else "Skill selection failed"
                if isinstance(exc, SkillSelectionError)
                else "Skill activation failed"
            )
            failed = AgentEvent(
                EventType.SKILL_ERROR,
                context.run_id,
                {
                    "error_type": type(exc).__name__,
                    "error": safe_error,
                },
            )
            await self._dispatcher.publish(failed)
            yield failed
            raise FrameworkSkillError(safe_error) from exc

        selected_by = {
            activation.name: activation.selected_by
            for activation in context.skill_state.active_skills
        }
        if not restored:
            for name in report.selected:
                selected = AgentEvent(
                    EventType.SKILL_SELECTED,
                    context.run_id,
                    {
                        "name": name,
                        "selected_by": selected_by[name],
                    },
                )
                await self._dispatcher.publish(selected)
                yield selected
        for activation in context.skill_state.active_skills:
            activated = AgentEvent(
                EventType.SKILL_ACTIVATED,
                context.run_id,
                {
                    "name": activation.name,
                    "version": activation.version,
                    "digest": activation.digest,
                    "source_id": activation.source_id,
                    "selected_by": activation.selected_by,
                    "resumed": restored,
                },
            )
            await self._dispatcher.publish(activated)
            yield activated

    def _tool_schemas(self, context: RunContext) -> tuple[Any, ...]:
        if self.skill_runtime is None:
            return tuple(self.tool_executor.registry.schemas())
        business_names = {
            tool.name
            for tool in self.tool_executor.registry
            if tool.name not in SKILL_RESOURCE_TOOL_NAMES
        }
        allowed = self.skill_runtime.allowed_tool_names(context)
        if allowed is None:
            selected = set(business_names)
        else:
            selected = set(allowed)
            if self.skill_runtime.has_resources(context):
                selected.add(SKILL_READ_TOOL_NAME)
            if self.skill_runtime.supports_resource_search(context):
                selected.add(SKILL_SEARCH_TOOL_NAME)
        return tuple(self.tool_executor.registry.schemas(selected))

    @property
    def _memory(self) -> MemoryService:
        return MemoryService(self.conversation_memory_policy, self._within)

    def _result(
        self,
        context: RunContext,
        reason: FinishReason,
        *,
        output: Any = None,
        error: str | None = None,
    ) -> AgentResult:
        metadata = {
            key: value
            for key, value in context.metadata.items()
            if not key.startswith("_moduagent_")
            and key
            not in {
                "execution_state",
                "validation",
                "requires_step_result",
                _PUBLIC_TOOL_TRACE_KEY,
            }
        }
        if isinstance(context.execution_state, ExecutionState):
            state = context.execution_state
            metadata["plan"] = state.plan.to_dict()
            metadata["plan_usage"] = {
                "phase": state.phase.value,
                "committed_steps": len(state.committed_results),
                "replans": state.replan_count,
                "finalization_calls": state.finalization_count,
            }
            total_tool_repairs = int(getattr(state, "total_tool_repairs", 0) or 0)
            if total_tool_repairs:
                metadata["plan_usage"]["tool_repairs"] = total_tool_repairs
            failure = self._normalized_execution_failure(
                getattr(state, "failure", None)
            )
            if failure is not None:
                metadata["failure"] = mask_sensitive(failure)
        tool_trace = self._normalized_tool_trace(
            context.metadata.get(_TOOL_TRACE_METADATA_KEY)
        )
        if tool_trace:
            for entry in tool_trace:
                call_id = entry.get("call_id")
                if isinstance(call_id, str):
                    failure_id = context.tool_failure_ids.get(call_id)
                    if failure_id:
                        entry["failure_id"] = failure_id
            metadata[_PUBLIC_TOOL_TRACE_KEY] = tool_trace
        if context.skill_state.catalog_digest:
            metadata["skill_usage"] = {
                "catalog_digest": context.skill_state.catalog_digest,
                "active_skills": len(context.skill_state.active_skills),
                "resource_reads": context.skill_state.resource_reads,
                "instruction_tokens": context.skill_state.instruction_tokens,
                "resource_tokens": context.skill_state.resource_tokens,
            }
        return AgentResult(
            run_id=context.run_id,
            session_id=context.request.session_id,
            output=output,
            messages=tuple(
                message
                for message in context.messages
                if not is_ephemeral_message(message)
            ),
            usage=context.usage,
            finish_reason=reason,
            error=error,
            metadata=metadata,
        )

    async def _persist_pending_messages(
        self,
        context: RunContext,
        deadline: float,
        lease: RedisRunLease | None = None,
    ) -> None:
        if not context.request.store_history:
            context.new_messages.clear()
            return
        if not context.new_messages:
            return
        append_once = getattr(self.conversation_store, "append_once", None)
        supports_idempotent = getattr(
            self.conversation_store,
            "supports_idempotent_append",
            callable(append_once),
        )
        if callable(append_once) and supports_idempotent is True:
            raw_batch = context.metadata.get(_PERSISTENCE_BATCH_METADATA_KEY, 0)
            if type(raw_batch) is not int or raw_batch < 0:
                raise ValueError("conversation persistence batch is invalid")
            args = (
                context.request.session_id,
                f"{context.run_id}:conversation:{raw_batch}",
                tuple(context.new_messages),
            )
            await self._persistence_within(
                deadline,
                lambda: (
                    append_once(*args)
                    if lease is None
                    else append_with_lease(self.conversation_store, lease, *args)
                ),
                operation="conversation",
            )
            context.metadata[_PERSISTENCE_BATCH_METADATA_KEY] = raw_batch + 1
            context.new_messages.clear()
            return
        existing = await self._persistence_within(
            deadline,
            lambda: self.conversation_store.load(context.request.session_id),
            operation="conversation",
        )
        existing_keys = {
            key
            for message in existing
            if (key := self._message_idempotency_key(message)) is not None
        }
        additions: list[Message] = []
        for message in context.new_messages:
            key = self._message_idempotency_key(message)
            if key is None or key not in existing_keys:
                additions.append(message)
                if key is not None:
                    existing_keys.add(key)
        if additions:
            await self._persistence_within(
                deadline,
                lambda: self.conversation_store.append(
                    context.request.session_id,
                    tuple(additions),
                ),
                operation="conversation",
            )
        context.new_messages.clear()

    async def _persist_safely(
        self, context: RunContext, lease: RedisRunLease | None = None
    ) -> None:
        if not context.new_messages:
            return
        try:
            deadline = asyncio.get_running_loop().time() + 1.0
            await self._persist_pending_messages(context, deadline, lease)
        except Exception:
            pass

    @staticmethod
    def _message_idempotency_key(
        message: Message,
    ) -> tuple[str, str, bool, bool] | None:
        run_id = message.metadata.get(_RUN_ID_METADATA_KEY)
        if not isinstance(run_id, str) or not run_id:
            return None
        return (
            run_id,
            message.role.value,
            message.metadata.get(_PUBLIC_FINAL_METADATA_KEY) is True,
            message.metadata.get("moduagent.public_input") is True,
        )

    async def _within(self, deadline: float, factory: Callable[[], Awaitable[T]]) -> T:
        remaining = self._remaining(deadline)
        return await asyncio.wait_for(factory(), timeout=remaining)

    async def _persistence_within(
        self,
        deadline: float,
        factory: Callable[[], Awaitable[T]],
        *,
        operation: str,
    ) -> T:
        try:
            return await self._within(deadline, factory)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            raise
        except PersistenceError:
            raise
        except Exception as exc:
            raise PersistenceError(f"{operation} persistence failed") from exc

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError
        return remaining

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, default=str)

    @classmethod
    def _resource_tokens(cls, value: Any) -> int:
        payload = cls._json(value).encode("utf-8")
        return max(1, (len(payload) + 2) // 3)
