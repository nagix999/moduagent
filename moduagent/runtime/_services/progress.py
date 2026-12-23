"""Shared run limits and progress tracking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from moduagent.errors import ExecutionInvariantError
from moduagent.execution.base import EngineContext
from moduagent.models import ModelResponse
from moduagent.runtime._services.diagnostics import current_step_id
from moduagent.runtime.model_guard import (
    ModelGuardSnapshot,
    NoProgressCircuitBreaker,
)
from moduagent.tools import (
    ToolResult,
    fingerprint_tool_arguments,
    is_tool_argument_fingerprint,
)


_MODEL_GUARD_POLICY_KEY = "_moduagent_model_guard"
_TOOL_PROGRESS_POLICY_KEY = "_moduagent_successful_tool_progress"


async def reserve_execution_group_budget(
    context: EngineContext,
    *,
    operation: str,
    count: int,
) -> None:
    """Durably reserve aggregate root/child usage before external work."""

    if count < 1:
        return
    ledger = context.run.budget_ledger
    if ledger is None:
        return
    lease = context.run.budget_lease
    execution_group_id = getattr(lease, "execution_group_id", None)
    if not isinstance(execution_group_id, str) or not execution_group_id:
        delegation_context = context.run.request.delegation_context
        execution_group_id = getattr(
            delegation_context,
            "execution_group_id",
            None,
        )
    if not isinstance(execution_group_id, str) or not execution_group_id:
        candidate = context.run.metadata.get("_moduagent_execution_group_id")
        execution_group_id = candidate if isinstance(candidate, str) else None
    if not execution_group_id:
        raise ExecutionInvariantError(
            "execution-group budget is missing an execution_group_id"
        )
    if operation == "model":
        reserve = getattr(ledger, "reserve_model_turn", None)
    elif operation == "tool":
        reserve = getattr(ledger, "reserve_tool_call", None)
    else:  # pragma: no cover - internal programming error
        raise ExecutionInvariantError("unknown execution-group budget operation")
    if not callable(reserve):
        raise ExecutionInvariantError(
            "execution-group budget ledger is missing a reservation method"
        )
    await reserve(execution_group_id, count=count)


@dataclass(slots=True)
class RunProgress:
    """Track model attempts, tool progress and the durable no-progress state."""

    main_model_only: bool = False
    _model_guard: NoProgressCircuitBreaker | None = None

    def bind(self, context: EngineContext) -> None:
        limits = context.config.limits
        raw_guard_state = context.run.policy_state.get(_MODEL_GUARD_POLICY_KEY)
        try:
            self._model_guard = (
                NoProgressCircuitBreaker(
                    max_model_turns=limits.max_model_turns,
                    no_progress_model_turn_threshold=(
                        limits.no_progress_model_turn_threshold
                    ),
                )
                if raw_guard_state is None
                else NoProgressCircuitBreaker.from_state(
                    raw_guard_state,
                    max_model_turns=limits.max_model_turns,
                    no_progress_model_turn_threshold=(
                        limits.no_progress_model_turn_threshold
                    ),
                )
            )
        except (TypeError, ValueError) as exc:
            raise ExecutionInvariantError(
                "checkpoint model guard state is invalid"
            ) from exc
        raw_tool_progress = context.run.policy_state.get(_TOOL_PROGRESS_POLICY_KEY)
        if raw_tool_progress is not None and not is_tool_argument_fingerprint(
            raw_tool_progress
        ):
            raise ExecutionInvariantError("checkpoint Tool progress state is invalid")
        self._sync_model_guard_state(context)

    async def before_model(
        self,
        context: EngineContext,
        *,
        phase: str,
    ) -> ModelGuardSnapshot:
        await reserve_execution_group_budget(
            context,
            operation="model",
            count=1,
        )
        guard = self._require_model_guard()
        try:
            guard_snapshot = guard.before_model_attempt(
                {
                    "engine_id": str(context.resolved_spec.get("engine_id", "unknown")),
                    "phase": phase,
                    "step_id": current_step_id(context),
                }
            )
        finally:
            self._sync_model_guard_state(context)
        return guard_snapshot

    def _observe_model_response(
        self,
        context: EngineContext,
        response: ModelResponse,
    ) -> ModelGuardSnapshot:
        guard = self._require_model_guard()
        try:
            return guard.observe_model_response(response)
        finally:
            self._sync_model_guard_state(context)

    def observe_response(
        self,
        context: EngineContext,
        response: ModelResponse,
        *,
        phase: str,
    ) -> ModelGuardSnapshot:
        snapshot = self._observe_model_response(context, response)
        if phase == "memory_summary":
            # Each successful summary batch consumes new source records. Its
            # text may legitimately be identical to the preceding folded
            # summary, so begin the next batch with fresh no-progress history.
            return self.mark_progress(context)
        return snapshot

    def abandon(
        self,
        context: EngineContext,
    ) -> ModelGuardSnapshot:
        guard = self._require_model_guard()
        try:
            snapshot = guard.abandon_model_attempt()
            # The reservation is durable. Replaying this failed request needs
            # another turn, unlike restoring an already accepted answer.
            safety = context.run.metadata.get("_moduagent_resume_safety")
            if snapshot.remaining_model_turns == 0 and safety != "manual_required":
                context.run.metadata["_moduagent_resume_safety"] = "not_resumable"
            return snapshot
        finally:
            self._sync_model_guard_state(context)

    def mark_progress(
        self,
        context: EngineContext,
    ) -> ModelGuardSnapshot:
        guard = self._require_model_guard()
        try:
            return guard.mark_progress()
        finally:
            self._sync_model_guard_state(context)

    def observe_tools(
        self,
        context: EngineContext,
        calls: tuple[Any, ...],
        results: tuple[ToolResult, ...],
    ) -> bool:
        """Reset no-progress only for a semantically new successful outcome.

        Provider call IDs, attempts, and durations are deliberately excluded.
        The checkpoint retains only a canonical SHA-256 fingerprint, never
        Tool arguments or results.
        """

        # The legacy direct runtime compares consecutive model decisions,
        # even when a tool returned successfully between them.
        if self.main_model_only:
            return False
        successful = [
            {
                "tool_name": call.name,
                "arguments": dict(
                    result.invocation_arguments
                    if result.invocation_arguments is not None
                    else call.arguments
                ),
                "value": result.value,
            }
            for call, result in zip(calls, results)
            if result.success
        ]
        if not successful:
            return False
        guard_state = context.run.policy_state.get(_MODEL_GUARD_POLICY_KEY)
        run_salt = guard_state.get("salt") if isinstance(guard_state, Mapping) else None
        digest = fingerprint_tool_arguments(
            {
                "run_salt": run_salt,
                "successful_tool_outcomes": successful,
            }
        )
        previous = context.run.policy_state.get(_TOOL_PROGRESS_POLICY_KEY)
        context.run.policy_state[_TOOL_PROGRESS_POLICY_KEY] = digest
        if previous == digest:
            return False
        self.mark_progress(context)
        return True

    def _require_model_guard(self) -> NoProgressCircuitBreaker:
        if self._model_guard is None:
            raise ExecutionInvariantError("model guard is not bound to a run")
        return self._model_guard

    def _sync_model_guard_state(self, context: EngineContext) -> None:
        guard = self._model_guard
        if guard is None:
            return
        context.run.policy_state[_MODEL_GUARD_POLICY_KEY] = dict(guard.to_state())
        snapshot = guard.snapshot
        context.run.metadata["_moduagent_model_turns"] = snapshot.model_turns
        context.run.metadata["_moduagent_no_progress_model_turns"] = (
            snapshot.no_progress_model_turns
        )
