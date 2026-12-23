"""Terminal error classification and safe projections for results and diagnostics."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from moduagent.approvals import ApprovalError
from moduagent.decision.planning import (
    _STEP_VALIDATION_CODES,
    _STEP_VALIDATION_LOCATIONS,
)
from moduagent.delegation.budget import BudgetExceeded
from moduagent.errors import (
    RunInProgressError,
    SessionInProgressError,
    RunLeaseLostError,
    RunLeaseUnavailableError,
    CancellationError,
    ConfigurationError,
    CheckpointNotFoundError,
    ExecutionInvariantError,
    MemoryError as FrameworkMemoryError,
    ModelInvocationError,
    ModuAgentError,
    OutputValidationError,
    PersistenceError,
    SkillError as FrameworkSkillError,
    StateMigrationError,
    ToolAuthorizationError,
    ToolInvocationError,
    UncertainToolOutcome,
    ToolRecoveryError,
    ToolValidationError,
)
from moduagent.execution.base import EngineOutcome
from moduagent.memory import ConversationMemoryOverflowError, MemoryIntegrityError
from moduagent.messages import FinishReason
from moduagent.models import ModelOutputIncompleteError, classify_model_error
from moduagent.output.validation import (
    ResultRejectedError,
    ToolRequirementError,
    ValidatorExecutionError,
)
from moduagent.runtime.context import RunContext, RunStatus
from moduagent.runtime.metadata import is_runtime_owned_metadata_key
from moduagent.runtime.model_guard import (
    ModelGuardTripped,
    ModelNoProgressError,
    ModelTurnBudgetExceeded,
)


_NON_RESUMABLE_GUARD_REASONS = frozenset(
    {
        FinishReason.MAX_STEPS,
        FinishReason.MAX_TOOL_CALLS,
        FinishReason.MAX_MODEL_TURNS,
        FinishReason.NO_PROGRESS,
    }
)
_ENGINE_OUTCOME_RUNTIME_METADATA_KEYS = frozenset(
    {"failure", "plan", "plan_usage", "validation_failure"}
)
_PRIMARY_FAILURE_LABEL = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


class UnsafeResume(StateMigrationError):
    """A known, public checkpoint safety status."""


@dataclass(frozen=True, slots=True)
class ExceptionDetails:
    """One classification shared by the public result and diagnostic capture."""

    category: str
    code: str
    component: str
    operation: str
    retryable: bool = False
    reason: FinishReason = FinishReason.ERROR

    def summary(self, error: Exception, *, resumable: bool) -> dict[str, Any]:
        if isinstance(
            error,
            (
                CheckpointNotFoundError,
                StateMigrationError,
                ModelGuardTripped,
                BudgetExceeded,
            ),
        ):
            resumable = False
        summary: dict[str, Any] = {
            "category": self.category,
            "code": self.code,
            "retryable": self.retryable,
            "resumable": resumable,
        }
        if isinstance(error, ResultRejectedError):
            summary["validation_action"] = error.decision.action.value
            if error.decision.code:
                summary["validation_code"] = error.decision.code
        if isinstance(error, ModelGuardTripped):
            snapshot = error.snapshot
            summary.update(
                {
                    "model_turns": snapshot.model_turns,
                    "max_model_turns": snapshot.max_model_turns,
                    "no_progress_model_turns": snapshot.no_progress_model_turns,
                    "no_progress_model_turn_threshold": (
                        snapshot.no_progress_model_turn_threshold
                    ),
                }
            )
        if type(error) is ModelOutputIncompleteError and error.finish_reason in {
            "timeout",
            "length",
            "max_tokens",
        }:
            summary["provider_finish_reason"] = error.finish_reason
        return summary


# Check subclasses before their parents, especially PersistenceError.
_EXCEPTION_KINDS = (
    (
        RunLeaseLostError,
        ExceptionDetails("concurrency", "run_lease_lost", "runtime", "ownership"),
    ),
    (
        RunLeaseUnavailableError,
        ExceptionDetails(
            "concurrency", "run_lease_unavailable", "runtime", "admission"
        ),
    ),
    (
        SessionInProgressError,
        ExceptionDetails(
            "concurrency", "session_in_progress", "runtime", "admission", retryable=True
        ),
    ),
    (
        RunInProgressError,
        ExceptionDetails("concurrency", "run_in_progress", "runtime", "admission"),
    ),
    (
        asyncio.TimeoutError,
        ExceptionDetails(
            "timeout",
            "run_timeout",
            "runtime",
            "deadline",
            retryable=True,
            reason=FinishReason.TIMEOUT,
        ),
    ),
    (
        CheckpointNotFoundError,
        ExceptionDetails(
            "persistence", "checkpoint_not_found", "persistence", "operation"
        ),
    ),
    (
        StateMigrationError,
        ExceptionDetails(
            "state_migration", "checkpoint_migration_failed", "persistence", "operation"
        ),
    ),
    (
        PersistenceError,
        ExceptionDetails(
            "persistence",
            "persistence_failed",
            "persistence",
            "operation",
            retryable=True,
        ),
    ),
    (
        ToolRequirementError,
        ExceptionDetails(
            "result_validation", "tool_requirement_failed", "output", "require"
        ),
    ),
    (
        ResultRejectedError,
        ExceptionDetails("result_validation", "result_rejected", "output", "validate"),
    ),
    (
        ValidatorExecutionError,
        ExceptionDetails("result_validation", "validator_error", "output", "validate"),
    ),
    (
        OutputValidationError,
        ExceptionDetails(
            "output_validation", "output_validation_failed", "output", "decode"
        ),
    ),
    (
        ToolAuthorizationError,
        ExceptionDetails(
            "tool_authorization", "tool_authorization_failed", "tool", "invoke"
        ),
    ),
    (
        ToolValidationError,
        ExceptionDetails("tool_validation", "tool_validation_failed", "tool", "invoke"),
    ),
    (
        ToolRecoveryError,
        ExceptionDetails("tool_recovery", "tool_recovery_failed", "runtime", "execute"),
    ),
    (
        ToolInvocationError,
        ExceptionDetails(
            "tool_invocation",
            "tool_invocation_failed",
            "tool",
            "invoke",
            retryable=True,
        ),
    ),
    (
        FrameworkMemoryError,
        ExceptionDetails("memory", "memory_preparation_failed", "memory", "prepare"),
    ),
    (
        FrameworkSkillError,
        ExceptionDetails("skill", "skill_activation_failed", "skill", "activate"),
    ),
    (
        ConfigurationError,
        ExceptionDetails(
            "configuration", "invalid_configuration", "configuration", "validate"
        ),
    ),
    (
        ExecutionInvariantError,
        ExceptionDetails(
            "execution_invariant", "execution_invariant_failed", "runtime", "execute"
        ),
    ),
    (
        CancellationError,
        ExceptionDetails("cancellation", "run_cancelled", "runtime", "execute"),
    ),
)


def classify_exception(error: Exception) -> ExceptionDetails:
    if isinstance(error, UncertainToolOutcome):
        return ExceptionDetails("recovery", "tool_outcome_unknown", "tool", "invoke")
    if isinstance(error, UnsafeResume):
        return ExceptionDetails(
            "recovery", "checkpoint_resume_blocked", "persistence", "resume"
        )
    if isinstance(error, ApprovalError):
        return ExceptionDetails("approval", error.code, "runtime", "approval")
    if isinstance(error, ModelTurnBudgetExceeded):
        return ExceptionDetails(
            "limit", error.code, "model", "guard", reason=FinishReason.MAX_MODEL_TURNS
        )
    if isinstance(error, ModelNoProgressError):
        return ExceptionDetails(
            "model_progress",
            error.code,
            "model",
            "guard",
            reason=FinishReason.NO_PROGRESS,
        )
    if isinstance(error, ModelGuardTripped):
        return ExceptionDetails("execution", "run_failed", "model", "guard")
    if isinstance(error, BudgetExceeded):
        reason = {
            "execution_group_model_turns_exceeded": FinishReason.MAX_MODEL_TURNS,
            "execution_group_tool_calls_exceeded": FinishReason.MAX_TOOL_CALLS,
            "execution_group_timeout": FinishReason.TIMEOUT,
        }.get(error.code, FinishReason.ERROR)
        return ExceptionDetails(
            "execution_group_budget",
            error.code,
            "runtime",
            "execution_group_budget",
            reason=reason,
        )
    if isinstance(error, ModelInvocationError):
        model = classify_model_error(error)
        return ExceptionDetails(
            model.category, model.code, "model", "invoke", retryable=model.retryable
        )
    for error_type, details in _EXCEPTION_KINDS:
        if isinstance(error, error_type):
            return details
    return ExceptionDetails("execution", "run_failed", "runtime", "execute")


def public_error(error: Exception, *, legacy_direct: bool) -> str:
    """Project an exception to the terminal result without raw provider data."""

    if isinstance(error, asyncio.TimeoutError):
        return "run timed out"
    if isinstance(error, StateMigrationError):
        if isinstance(error, UnsafeResume):
            return str(error) if legacy_direct else "checkpoint is not safely resumable"
        return "checkpoint state migration failed"
    if isinstance(error, CheckpointNotFoundError):
        return "checkpoint not found"
    if isinstance(error, PersistenceError):
        return "persistence operation failed"
    if isinstance(error, OutputValidationError):
        # Keep the 0.4.0 public string stable; structured diagnostics carry
        # the more precise output-validation classification.
        return "run failed"
    if isinstance(error, FrameworkMemoryError) and not isinstance(
        error,
        (ConversationMemoryOverflowError, MemoryIntegrityError),
    ):
        return "conversation memory preparation failed"
    if isinstance(error, ModuAgentError):
        message = " ".join(
            "".join(
                character if character.isprintable() else " "
                for character in str(error)
            ).split()
        )
        if message:
            return message[:512]
    return "run failed"


def project_primary_failure(value: Any) -> dict[str, Any]:
    """Return only bounded, structured fields from an internal failure summary."""

    if not isinstance(value, Mapping):
        return {}
    projected: dict[str, Any] = {}
    for key in ("component", "operation", "phase", "category", "code"):
        item = value.get(key)
        if isinstance(item, str) and _PRIMARY_FAILURE_LABEL.fullmatch(item):
            projected[key] = item
    failure_id = value.get("failure_id")
    if (
        isinstance(failure_id, str)
        and 0 < len(failure_id) <= 256
        and all(character.isprintable() for character in failure_id)
    ):
        projected["failure_id"] = failure_id
    step_id = value.get("step_id")
    if (
        isinstance(step_id, str)
        and 0 < len(step_id) <= 256
        and all(character.isprintable() for character in step_id)
    ):
        projected["step_id"] = step_id
    attempt = value.get("attempt")
    if type(attempt) is int and 0 <= attempt <= 1_000_000:
        projected["attempt"] = attempt
    retryable = value.get("retryable")
    if type(retryable) is bool:
        projected["retryable"] = retryable
    return projected


def diagnostic_location(
    context: RunContext,
) -> tuple[str | None, str | None, int | None]:
    state = context.execution_state
    phase_value = getattr(state, "phase", None)
    phase = getattr(phase_value, "value", phase_value)
    if not isinstance(phase, str) or not phase:
        phase = None

    step_id = getattr(state, "current_step_id", None)
    attempt = None
    step_execution = getattr(state, "step_execution", None)
    if step_execution is not None:
        step_id = getattr(step_execution, "current_step_id", step_id)
        attempt = getattr(step_execution, "step_attempt_count", None)
    if not isinstance(step_id, str) or not step_id:
        step_id = None
    if type(attempt) is not int or attempt < 1:
        attempt = None
    return phase, step_id, attempt


def project_outcome_metadata(
    metadata: Mapping[str, Any],
) -> Mapping[str, Any]:
    projected: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str):
            continue
        if (
            is_runtime_owned_metadata_key(key)
            and key not in _ENGINE_OUTCOME_RUNTIME_METADATA_KEYS
        ):
            continue
        if key == "validation_failure":
            safe_validation = _project_validation_failure(value)
            if safe_validation is not None:
                projected[key] = safe_validation
            continue
        projected[key] = value
    return projected


def _project_validation_failure(value: Any) -> Mapping[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    code = value.get("code")
    location = value.get("location")
    if (
        not isinstance(code, str)
        or code not in _STEP_VALIDATION_CODES
        or not isinstance(location, str)
        or location not in _STEP_VALIDATION_LOCATIONS
    ):
        return None
    projected: dict[str, Any] = {
        "code": code,
        "location": location,
    }
    cause_code = value.get("cause_code")
    if (
        isinstance(cause_code, str)
        and cause_code in _STEP_VALIDATION_CODES
        and cause_code != code
    ):
        projected["cause_code"] = cause_code
    phase = value.get("phase")
    if isinstance(phase, str) and phase in {
        "act_tool",
        "failed",
        "step_result",
        "step_validate",
    }:
        projected["phase"] = phase
    step_id = value.get("step_id")
    if (
        isinstance(step_id, str)
        and 0 < len(step_id) <= 256
        and all(character.isprintable() for character in step_id)
    ):
        projected["step_id"] = step_id
    attempt = value.get("attempt")
    if type(attempt) is int and 0 <= attempt <= 1_000_000:
        projected["attempt"] = attempt
    return projected


_OUTCOME_CODES = {
    FinishReason.TIMEOUT: ("timeout", "run_timeout", True),
    FinishReason.CANCELLED: ("cancellation", "run_cancelled", False),
    FinishReason.MAX_STEPS: ("limit", "max_steps_exceeded", False),
    FinishReason.MAX_TOOL_CALLS: ("limit", "max_tool_calls_exceeded", False),
    FinishReason.MAX_MODEL_TURNS: ("limit", "max_model_turns_exceeded", False),
    FinishReason.NO_PROGRESS: ("model_progress", "model_no_progress", False),
    FinishReason.ERROR: ("execution", "execution_failed", False),
}


def recovery_metadata(run: RunContext, metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Choose a safe caller action after diagnostics have classified the cause."""
    summary = dict(metadata["error_summary"])
    safety = run.metadata.get("_moduagent_resume_safety")
    # A transient model error does not establish that repeating a write is safe.
    attempted = run.policy_state.get("_moduagent_tool_intent")
    if attempted or safety == "manual_required" or run.request.resume_run_id:
        summary["retryable"] = False
    if summary.get("resumable"):
        action = "RESUME"
    elif attempted or summary.get("code") in {
        "run_in_progress",
        "run_lease_lost",
        "approval_conflict",
    }:
        action = "RECONCILE"
    elif summary.get("code") == "session_in_progress" and run.request.resume_run_id:
        action = "RECONCILE"
    elif safety == "manual_required" or summary.get("validation_action") == "review":
        action = "MANUAL_REVIEW"
    elif summary.get("retryable"):
        action = "RETRY"
    else:
        action = "STOP"
    keys = run.policy_state.get("_moduagent_outcome_keys")
    if action == "RECONCILE" and keys:
        metadata = {**metadata, "reconciliation_keys": tuple(keys)}
    return {**metadata, "error_summary": summary, "recovery_action": action}


def mark_terminal(run: RunContext, reason: FinishReason) -> bool:
    """Record the terminal state before persistence. Return whether it failed."""

    failed = reason in _OUTCOME_CODES
    if reason is FinishReason.CANCELLED:
        run.status = RunStatus.CANCELLED
    else:
        run.status = RunStatus.FAILED if failed else RunStatus.COMPLETED
    run.metadata["_moduagent_terminal_reason"] = reason.value
    if reason in _NON_RESUMABLE_GUARD_REASONS:
        run.metadata["_moduagent_resume_safety"] = "not_resumable"
    return failed


def _outcome_summary(outcome: EngineOutcome, resumable: bool) -> dict[str, Any]:
    category, code, retryable = _OUTCOME_CODES[outcome.finish_reason]
    validation = _project_validation_failure(outcome.metadata.get("validation_failure"))
    if validation is not None:
        return {
            "category": "step_validation",
            "code": validation["code"],
            "component": "policy",
            "operation": validation["location"],
            "retryable": False,
            "resumable": resumable,
            **{
                key: validation[key]
                for key in ("phase", "step_id", "attempt")
                if key in validation
            },
        }
    failure = outcome.metadata.get("failure")
    if isinstance(failure, Mapping):
        category = "tool_recovery"
        reason = failure.get("reason")
        if isinstance(reason, str) and reason:
            code = reason[:128]
        retryable = bool(failure.get("retryable", False))
    return {
        "category": category,
        "code": code,
        "retryable": retryable,
        "resumable": (
            resumable and outcome.finish_reason not in _NON_RESUMABLE_GUARD_REASONS
        ),
    }


def outcome_summary(
    run: RunContext, outcome: EngineOutcome, *, resumable: bool
) -> dict[str, Any]:
    summary = _outcome_summary(outcome, resumable)
    primary = project_primary_failure(run.primary_failure)
    if primary:
        summary.update(primary)
        return summary
    failure = outcome.metadata.get("failure")
    if isinstance(failure, Mapping):
        call_id = failure.get("call_id")
        failure_id = (
            run.tool_failure_ids.get(call_id) if isinstance(call_id, str) else None
        )
        if failure_id:
            phase, step_id, attempt = diagnostic_location(run)
            summary.update(
                {
                    "failure_id": failure_id,
                    "component": "tool",
                    "operation": "invoke",
                    **({} if phase is None else {"phase": phase}),
                    **({} if step_id is None else {"step_id": step_id}),
                    **({} if attempt is None else {"attempt": attempt}),
                }
            )
    return summary
