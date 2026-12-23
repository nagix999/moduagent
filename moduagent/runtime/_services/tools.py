"""Tool execution, delegation, resource limits and audit records."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from moduagent.approvals import ApprovalError
from moduagent.errors import (
    ExecutionInvariantError,
    ModuAgentError,
    SkillError,
    ToolInvocationError,
    UncertainToolOutcome,
)
from moduagent.execution._approval import consume_approval
from moduagent.execution.base import EngineContext
from moduagent.messages import ToolCall
from moduagent.persistence._lease import RedisRunLease
from moduagent.runtime._services.diagnostics import FailureRecorder, current_step_id
from moduagent.runtime._services.events import ServiceEvents
from moduagent.runtime._services.persistence import PersistenceService
from moduagent.runtime._services.progress import (
    RunProgress,
    reserve_execution_group_budget,
)
from moduagent.runtime.context import RunContext, RunStatus
from moduagent.runtime.events import AgentEvent, EventType, EventVisibility
from moduagent.skills.runtime import SkillRuntime
from moduagent.skills.tools import SKILL_RESOURCE_TOOL_NAMES
from moduagent.tools.base import require_reconciliation
from moduagent.tools import (
    FailureProjector,
    InternalToolFailure,
    ToolBatchOutcome,
    ToolError,
    ToolErrorType,
    ToolExecutionContext,
    ToolExecutionIdentity,
    ToolExecutor,
    ToolFailureClassification,
    ToolRepairConstraint,
    ToolResult,
    ToolSafetyProfile,
    ToolSchema,
)


def _contains_unsupported_projection(value: Any) -> bool:
    if isinstance(value, Mapping):
        if "unsupported_type" in value:
            return True
        return any(_contains_unsupported_projection(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_unsupported_projection(item) for item in value)
    return False


@dataclass(slots=True)
class ToolService:
    """Own the pre-invocation checks, execution and auditing for tool batches."""

    executor: ToolExecutor
    lease: RedisRunLease | None
    schemas: Callable[[RunContext], tuple[ToolSchema, ...]]
    record_trace: Callable[[RunContext, ToolCall, ToolResult], None]
    identity: Mapping[str, Any]
    resource_tokens: Callable[[Any], int]
    skill_runtime: SkillRuntime | None
    remaining: Callable[[], float]
    progress: RunProgress
    persistence: PersistenceService
    failures: FailureRecorder
    events: ServiceEvents

    def tool_schemas(
        self,
        context: EngineContext,
        names: frozenset[str] | None = None,
    ) -> tuple[ToolSchema, ...]:
        available = tuple(self.schemas(context.run))
        if names is None:
            return available
        by_name = {schema.name: schema for schema in available}
        unknown = names.difference(by_name)
        if unknown:
            raise ValueError(
                "unknown or unavailable tools: " + ", ".join(sorted(unknown))
            )
        return tuple(schema for schema in available if schema.name in names)

    async def _capture_tool_batch_failure(
        self,
        context: EngineContext,
        exception: BaseException,
    ) -> str | None:
        timed_out = isinstance(exception, asyncio.TimeoutError)
        return await self.failures.capture(
            context,
            exception,
            component="tool",
            operation="execute_batch",
            phase="act",
            step_id=current_step_id(context),
            attempt=None,
            category="timeout" if timed_out else "tool_invocation",
            code="tool_timeout" if timed_out else "tool_execution_failed",
            retryable=timed_out,
            terminal=True,
        )

    async def preflight_tools(
        self,
        context: EngineContext,
        calls: tuple[ToolCall, ...],
        *,
        review: bool,
        turns: int,
        last_step: bool,
    ) -> tuple[ToolCall, ...]:
        if not isinstance(self.executor, ToolExecutor):
            if review:
                raise ApprovalError("approval_unsupported_executor")
            return calls
        remaining = context.config.limits.max_model_turns - context.run.metadata.get(
            "_moduagent_model_turns", 0
        )
        if (last_step or remaining < turns) and (
            review
            or any(
                getattr(
                    self.executor.registry.get(call.name), "side_effect_level", None
                )
                == "write"
                for call in calls
            )
        ):
            raise ApprovalError("insufficient_completion_budget")
        if not review:
            return calls
        self._validate_skill_resource_batch(context, calls)
        context.result_contract.before_batch(
            context.run, (call.name for call in calls), reserve=False
        )
        try:
            prepared = await self.executor.runtime.prepare_review(
                calls, self._execution_context(context, calls, reserve=False)
            )
        except PermissionError:
            raise ApprovalError("approval_unauthorized") from None
        except Exception:
            raise ApprovalError("approval_invalid_input") from None
        policy = context.result_contract.policy
        if policy is not None:
            await policy.check(context.run, "before_tools", deepcopy(prepared), "act")
        return prepared

    def _execution_context(
        self,
        context: EngineContext,
        calls: tuple[ToolCall, ...],
        *,
        reserve: bool = True,
    ) -> ToolExecutionContext:
        from moduagent.delegation import (
            DELEGATION_EVENT_CALLBACK_KEY,
            DelegationEvent,
        )

        async def publish_delegation_event(event: DelegationEvent) -> None:
            if not isinstance(event, DelegationEvent):
                raise TypeError("delegation event callback requires DelegationEvent")
            expected_group = context.run.metadata.get("_moduagent_execution_group_id")
            if event.execution_group_id != expected_group:
                raise ExecutionInvariantError(
                    "delegation event execution group does not match the run"
                )
            parent_context = context.run.metadata.get(
                "_moduagent_parent_delegation_context"
            )
            parent_lineage = getattr(parent_context, "lineage", None)
            current_call_ids = {
                call.id for call in calls if isinstance(getattr(call, "id", None), str)
            }
            if (
                parent_lineage is None
                or event.caller != parent_lineage.agent_ref
                or event.lineage != parent_lineage
                or event.parent_tool_call_id not in current_call_ids
                or not isinstance(event.child_run_id, str)
                or not event.child_run_id
            ):
                raise ExecutionInvariantError(
                    "delegation event lineage does not match the parent run"
                )
            projection = event.to_dict()
            identity = self.identity
            published = await self.events.dispatcher.publish_related_delegation_event(
                AgentEvent(
                    EventType(event.type.value),
                    context.run.run_id,
                    {
                        key: projection[key]
                        for key in (
                            "parent_tool_call_id",
                            "caller_agent_id",
                            "callee_agent_id",
                            "status",
                            "code",
                        )
                    },
                    visibility=EventVisibility.INTERNAL,
                    execution_group_id=event.execution_group_id,
                    root_run_id=identity["root_run_id"],
                    parent_run_id=identity["parent_run_id"],
                    child_run_id=event.child_run_id,
                    delegation_id=event.delegation_id,
                    agent_id=identity["agent_id"],
                    agent_version=identity["agent_version"],
                    depth=identity["depth"],
                ),
            )
            await self.events.buffer.enqueue(published)

        delegation_metadata = {
            key: context.run.metadata[key]
            for key in (
                "_moduagent_parent_delegation_context",
                "_moduagent_execution_group_id",
            )
            if key in context.run.metadata
        }
        delegation_metadata[DELEGATION_EVENT_CALLBACK_KEY] = publish_delegation_event
        tenant_id = context.run.metadata.get("_moduagent_tenant")
        principal_id = context.run.metadata.get("_moduagent_principal")
        trusted_identity = (
            ToolExecutionIdentity(
                tenant_id=tenant_id,
                principal_id=principal_id,
                delegated=context.run.request.delegation_context is not None,
            )
            if isinstance(tenant_id, str) and isinstance(principal_id, str)
            else None
        )
        batch = context.run.policy_state.get("_moduagent_tool_batch", 0) + 1
        if reserve:
            context.run.policy_state["_moduagent_tool_batch"] = batch
        return ToolExecutionContext(
            run_id=context.run.run_id,
            _batch_index=batch,
            _on_invoke=lambda: context.run.count_tools("tool_invocations"),
            _reviewed="_moduagent_pending_approval" in context.run.policy_state,
            _before_invoke=self.lease.refresh if self.lease is not None else None,
            session_id=context.run.request.session_id,
            user_context=dict(context.run.request.user_context),
            metadata={
                "agent": context.config.name,
                "active_skills": [
                    activation.to_dict()
                    for activation in context.run.skill_state.active_skills
                ],
                **delegation_metadata,
            },
            trusted_identity=trusted_identity,
        )

    async def execute_tool_batch(
        self,
        context: EngineContext,
        calls: tuple[ToolCall, ...],
        *,
        allowed_tools: frozenset[str] | None,
        repair_constraint: ToolRepairConstraint | None,
    ) -> ToolBatchOutcome:
        if context.run.policy_failure is not None:
            raise context.run.policy_failure
        if allowed_tools is not None:
            disallowed = sorted({call.name for call in calls}.difference(allowed_tools))
            if disallowed:
                raise ExecutionInvariantError(
                    "Engine attempted tools outside its scope: " + ", ".join(disallowed)
                )
        execute = getattr(self.executor, "execute_batch", None)
        legacy = not callable(execute)
        if legacy:
            execute = getattr(self.executor, "execute_many", None)
        if not callable(execute):
            raise ToolInvocationError("Tool executor must provide a batch operation")
        if len({call.id for call in calls}) != len(calls):
            raise ToolInvocationError("duplicate tool call IDs in one batch")
        policy = context.result_contract.policy
        if policy is not None:
            try:
                await policy.check(context.run, "before_tools", calls, "act")
            except Exception:
                context.run.count_tools("tool_rejected", len(calls))
                raise
        tool_context = self._execution_context(context, calls)
        if tool_context._reviewed:
            try:
                await self.executor.runtime.prepare_review(
                    deepcopy(calls), tool_context
                )
            except PermissionError:
                context.run.count_tools("tool_rejected", len(calls))
                raise ApprovalError("approval_unauthorized") from None
            except Exception:
                context.run.count_tools("tool_rejected", len(calls))
                raise ApprovalError("approval_mismatch") from None
        capabilities = context.model_capabilities
        parallel = bool(
            context.config.limits.parallel_tool_calls
            and getattr(capabilities, "parallel_tool_calling", True)
        )
        self._validate_skill_resource_batch(context, calls)
        context.result_contract.before_batch(context.run, (call.name for call in calls))
        await reserve_execution_group_budget(
            context,
            operation="tool",
            count=len(calls),
        )
        # Keep this cumulative even without a checkpoint store or a public trace.
        # Unknown and custom executors default to potentially effectful.
        registry = (
            self.executor.registry if isinstance(self.executor, ToolExecutor) else None
        )
        state = context.run.policy_state
        prior_intent = state.get("_moduagent_tool_intent")
        candidates = set()
        for call in calls:
            tool = registry.get(call.name) if registry is not None else None
            if (
                getattr(tool, "side_effect_level", None) not in ("none", "read")
                or getattr(tool, "idempotent", False) is not True
            ):
                candidates.add(call.id)
        if candidates:
            state["_moduagent_tool_intent"] = True
        if policy and policy.approval:
            await consume_approval(context, calls)
        keys = [
            tool_context.for_call(call.id).idempotency_key
            for call in calls
            if registry is None
            or getattr(registry.get(call.name), "side_effect_level", None)
            not in ("none", "read")
        ]
        if keys:
            context.run.policy_state.setdefault("_moduagent_outcome_keys", []).extend(
                keys
            )
        await self.persistence.before_tools(context)
        for call in calls:
            await self.events.defer_event(
                context,
                AgentEvent(
                    EventType.TOOL_STARTED,
                    context.run.run_id,
                    {
                        "tool_call": call,
                        "step": context.run.step,
                    },
                    visibility=EventVisibility.INTERNAL,
                ),
            )
        context.run.status = RunStatus.WAITING_FOR_TOOLS
        try:
            try:
                timeout = self.remaining()
                outcome = await asyncio.wait_for(
                    execute(
                        calls,
                        tool_context,
                        parallel=parallel,
                        max_parallel=context.config.limits.max_parallel_tools,
                        repair_constraint=repair_constraint,
                    ),
                    timeout=timeout,
                )
            except (asyncio.TimeoutError, asyncio.CancelledError, ModuAgentError):
                raise
            except Exception as exc:
                raise ToolInvocationError("tool execution failed") from exc
            if legacy:
                outcome = self._legacy_tool_outcome(calls, outcome)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._capture_tool_batch_failure(context, exc)
            await self._queue_tool_execution_failure(
                context,
                calls,
                timed_out=isinstance(exc, asyncio.TimeoutError),
            )
            raise
        finally:
            context.run.status = RunStatus.RUNNING
        if not isinstance(outcome, ToolBatchOutcome):
            error = ToolInvocationError("tool executor returned mismatched results")
            await self._capture_tool_batch_failure(context, error)
            await self._queue_tool_execution_failure(context, calls)
            raise error
        outcome = self._apply_skill_resource_limits(context, outcome)
        for result in outcome.results:
            if result.success:
                context.run.count_tools("tool_successes")
            elif result.attempts:
                context.run.count_tools("tool_failures")
            else:
                context.run.count_tools("tool_rejected")
        # Only a returned built-in batch can establish non-invocation.
        # Keep the durable pre-dispatch intent on cancellation or lost replies.
        if registry is not None and candidates and not prior_intent:
            candidates.difference_update(
                item.call_id for item in outcome.results if not item.attempts
            )
            if not candidates:
                state.pop("_moduagent_tool_intent", None)
        uncertain = False
        if registry is not None and keys:
            # Before dispatch all keys are candidates. A returned batch lets
            # us exclude calls known to have never started.
            unstarted = {
                tool_context.for_call(item.call_id).idempotency_key
                for item in outcome.results
                if not item.attempts
            }
            state["_moduagent_outcome_keys"] = [
                key for key in state["_moduagent_outcome_keys"] if key not in unstarted
            ]
            uncertain = any(
                item.attempts
                and not item.success
                and require_reconciliation(registry.get(item.tool_name))
                for item in outcome.results
            )
            if uncertain:
                context.run.metadata["_moduagent_resume_safety"] = "manual_required"
        if policy is not None:
            await policy.check(context.run, "after_tools", outcome.results, "act")
        context.result_contract.after_batch(context.run, outcome)
        safe_views = {view.call_id: view for view in outcome.sanitized_failure_views}
        internal_failures = {failure.call_id: failure for failure in outcome.failures}
        for call, result in zip(outcome.calls, outcome.results):
            self.record_trace(context.run, call, result)
            failure_payload = (
                None
                if result.success or result.call_id not in safe_views
                else safe_views[result.call_id].to_dict()
            )
            internal_failure = internal_failures.get(result.call_id)
            failure_id = getattr(internal_failure, "failure_id", None)
            if (
                isinstance(failure_payload, dict)
                and isinstance(failure_id, str)
                and failure_id
            ):
                failure_payload["failure_id"] = failure_id
                context.run.tool_failure_ids[result.call_id] = failure_id
            await self._queue_tool_completed(
                context,
                call,
                result,
                failure=failure_payload,
            )
        self.progress.observe_tools(
            context,
            outcome.calls,
            outcome.results,
        )
        if uncertain:
            failure = UncertainToolOutcome("write outcome needs reconciliation")
            context.run.policy_failure = failure
            raise failure
        return outcome

    async def record_tool_result(
        self,
        context: EngineContext,
        call: ToolCall,
        result: ToolResult,
    ) -> None:
        """Record an Engine-created rejection in the common audit trace."""

        if not isinstance(result, ToolResult):
            raise TypeError("result must be a ToolResult")
        self.record_trace(context.run, call, result)
        failure = None
        if not result.success:
            error = result.error
            recovery = getattr(getattr(error, "recovery", None), "value", None)
            failure = {
                "type": getattr(
                    getattr(error, "type", None),
                    "value",
                    ToolErrorType.EXECUTION_ERROR.value,
                ),
                "reason": (
                    getattr(error, "reason", None)
                    or ToolErrorType.EXECUTION_ERROR.value
                ),
                "retryable": bool(getattr(error, "retryable", False)),
                **({} if recovery is None else {"recovery": recovery}),
            }
        await self._queue_tool_completed(
            context,
            call,
            result,
            failure=failure,
        )
        self.progress.observe_tools(
            context,
            (call,),
            (result,),
        )

    async def _queue_tool_completed(
        self,
        context: EngineContext,
        call: ToolCall,
        result: ToolResult,
        *,
        failure: Mapping[str, Any] | None,
    ) -> None:
        await self.events.defer_event(
            context,
            AgentEvent(
                EventType.TOOL_COMPLETED,
                context.run.run_id,
                {
                    "tool_call": call,
                    "result": result,
                    "success": result.success,
                    "step": context.run.step,
                    **({} if failure is None else {"failure": dict(failure)}),
                },
                visibility=EventVisibility.INTERNAL,
            ),
        )

    async def _queue_tool_execution_failure(
        self,
        context: EngineContext,
        calls: tuple[ToolCall, ...],
        *,
        timed_out: bool = False,
    ) -> None:
        error_type = (
            ToolErrorType.TIMEOUT if timed_out else ToolErrorType.EXECUTION_ERROR
        )
        for call in calls:
            result = ToolResult.failed(
                call_id=call.id,
                tool_name=call.name,
                error=ToolError(
                    error_type,
                    (
                        "tool execution timed out"
                        if timed_out
                        else "tool execution failed"
                    ),
                    reason=error_type.value,
                ),
            )
            self.record_trace(context.run, call, result)
            await self._queue_tool_completed(
                context,
                call,
                result,
                failure={
                    "type": error_type.value,
                    "reason": error_type.value,
                    "retryable": False,
                },
            )

    @staticmethod
    def _legacy_tool_outcome(
        calls: tuple[ToolCall, ...],
        raw_results: Any,
    ) -> ToolBatchOutcome:
        error = "tool executor returned mismatched results"
        if not isinstance(raw_results, (tuple, list)):
            raise ToolInvocationError(error)
        results = tuple(raw_results)
        if len(results) != len(calls):
            raise ToolInvocationError(error)
        for call, result in zip(calls, results):
            try:
                if not isinstance(result, ToolResult):
                    raise TypeError
                # Reconstruct to re-run dataclass invariants in case a custom
                # executor mutated a frozen ToolResult with object.__setattr__.
                checked = ToolResult(
                    call_id=result.call_id,
                    tool_name=result.tool_name,
                    success=result.success,
                    value=result.value,
                    error=result.error,
                    attempts=result.attempts,
                    duration_seconds=result.duration_seconds,
                    invocation_arguments=result.invocation_arguments,
                    repair_safe=result.repair_safe,
                )
                if checked.call_id != call.id or checked.tool_name != call.name:
                    raise ValueError
                model_payload = json.loads(checked.model_content())
                if _contains_unsupported_projection(model_payload):
                    raise ValueError
                if not checked.success:
                    # The rich failure classification cannot be reconstructed
                    # safely from an arbitrary legacy executor.
                    raise ValueError
            except Exception:
                raise ToolInvocationError(error) from None
        try:
            return ToolBatchOutcome(calls=tuple(calls), results=results)
        except Exception:
            raise ToolInvocationError(error) from None

    def _validate_skill_resource_batch(
        self,
        context: EngineContext,
        calls: tuple[ToolCall, ...],
    ) -> None:
        resource_calls = tuple(
            call for call in calls if call.name in SKILL_RESOURCE_TOOL_NAMES
        )
        if not resource_calls:
            return
        business_calls = tuple(
            call for call in calls if call.name not in SKILL_RESOURCE_TOOL_NAMES
        )
        if business_calls:
            raise SkillError(
                "a model response cannot mix Skill resource and business tools"
            )
        if self.skill_runtime is None:
            raise SkillError("Skill resource tools are not configured")
        next_reads = context.run.skill_state.resource_reads + len(resource_calls)
        if next_reads > self.skill_runtime.limits.max_resource_reads:
            raise SkillError("Skill resource read limit exceeded")
        context.run.skill_state = replace(
            context.run.skill_state,
            resource_reads=next_reads,
        )

    def _apply_skill_resource_limits(
        self,
        context: EngineContext,
        outcome: ToolBatchOutcome,
    ) -> ToolBatchOutcome:
        if self.skill_runtime is None or not any(
            call.name in SKILL_RESOURCE_TOOL_NAMES for call in outcome.calls
        ):
            return outcome
        results = list(outcome.results)
        failure_by_call = {failure.call_id: failure for failure in outcome.failures}
        view_by_call = {view.call_id: view for view in outcome.sanitized_failure_views}
        for index, (call, result) in enumerate(zip(outcome.calls, outcome.results)):
            if call.name not in SKILL_RESOURCE_TOOL_NAMES or not result.success:
                continue
            added_tokens = self.resource_tokens(result.value)
            next_tokens = context.run.skill_state.resource_tokens + added_tokens
            total_tokens = context.run.skill_state.instruction_tokens + next_tokens
            limits = self.skill_runtime.limits
            if (
                next_tokens > limits.max_resource_tokens
                or total_tokens > limits.max_total_skill_tokens
            ):
                error = ToolError(
                    ToolErrorType.RESULT_TOO_LARGE,
                    "Skill resource token budget exceeded",
                )
                rejected = ToolResult.failed(
                    call_id=call.id,
                    tool_name=call.name,
                    error=error,
                    attempts=result.attempts,
                    duration_seconds=result.duration_seconds,
                )
                results[index] = rejected
                classification = ToolFailureClassification(
                    error_type=ToolErrorType.RESULT_TOO_LARGE,
                    stable_reason=ToolErrorType.RESULT_TOO_LARGE.value,
                    safe_message=error.message,
                )
                failure = InternalToolFailure(
                    call_id=call.id,
                    tool_name=call.name,
                    classification=classification,
                    safety_profile=ToolSafetyProfile(),
                    attempts=rejected.attempts,
                )
                failure_by_call[call.id] = failure
                view_by_call[call.id] = FailureProjector().project(
                    failure,
                    include_safe_message=True,
                )
            else:
                context.run.skill_state = replace(
                    context.run.skill_state,
                    resource_tokens=next_tokens,
                )
        failures = tuple(
            failure_by_call[result.call_id] for result in results if not result.success
        )
        views = tuple(
            view_by_call[result.call_id] for result in results if not result.success
        )
        return ToolBatchOutcome(
            calls=outcome.calls,
            results=tuple(results),
            failures=failures,
            sanitized_failure_views=views,
        )
