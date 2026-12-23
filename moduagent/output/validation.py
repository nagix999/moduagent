"""Opt-in checks around provider attempts, tool batches and final answers."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from moduagent.approvals import ApprovalPolicy
from moduagent.errors import ConfigurationError, OutputValidationError
from moduagent.resume_context import ResumeContextPolicy

if TYPE_CHECKING:
    from moduagent.runtime.context import RunContext
    from moduagent.tools import ToolBatchOutcome

_TOOL_STATUS = "_moduagent_required_tools"
_SUCCEEDED = "_moduagent_successful_tools"
_ACCEPTED = "_moduagent_result_accepted"


class ToolRequirementError(OutputValidationError):
    """A required Tool was missing, repeated or unsuccessful."""


class ValidationAction(str, Enum):
    PASS = "pass"
    STOP = "stop"
    REVIEW = "review"
    REGENERATE = "regenerate"
    REPLAN = "replan"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """A requested disposition. Codes must be content-free application IDs."""

    passed: bool
    code: str = ""
    action: ValidationAction | str | None = None
    message: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if type(self.passed) is not bool:
            raise ValueError("passed must be a bool")
        default = ValidationAction.PASS if self.passed else ValidationAction.STOP
        action = default if self.action is None else ValidationAction(self.action)
        if self.passed != (action is ValidationAction.PASS):
            raise ValueError("inconsistent validation action")
        if not isinstance(self.code, str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]{0,64}", self.code
        ):
            raise ValueError("validation code must be a stable identifier")
        if not isinstance(self.message, str) or len(self.message) > 512:
            raise ValueError("regeneration guidance must be at most 512 characters")
        object.__setattr__(self, "action", action)


class ResultRejectedError(OutputValidationError):
    """Keep free-form feedback out of exception messages and telemetry."""

    def __init__(self, reason: str, decision: ValidationResult | None = None) -> None:
        super().__init__(reason)
        self.decision = decision or ValidationResult(False)


class ValidatorExecutionError(OutputValidationError):
    """The application check raised or returned an invalid decision."""


PolicyCheck = Callable[
    ..., bool | ValidationResult | Awaitable[bool | ValidationResult]
]
_HOOKS = ("before_model", "after_model", "before_tools", "after_tools")


@dataclass(frozen=True, slots=True)
class PolicyContext:
    run_id: str
    session_id: str
    stage: str
    phase: str
    attempt: int


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    """Versioned application checks. Only final validators can request more work."""

    name: str
    version: str
    before_model: PolicyCheck | None = field(default=None, repr=False)
    after_model: PolicyCheck | None = field(default=None, repr=False)
    before_tools: PolicyCheck | None = field(default=None, repr=False)
    after_tools: PolicyCheck | None = field(default=None, repr=False)
    max_regenerations: int = 0
    allow_replan: bool = False
    approval: ApprovalPolicy | None = None
    resume_context: ResumeContextPolicy | None = None

    def __post_init__(self) -> None:
        for value in (self.name, self.version):
            if not isinstance(value, str) or not re.fullmatch(
                r"[A-Za-z0-9_.-]{1,128}", value
            ):
                raise ConfigurationError("policy name and version need stable IDs")
        for stage in _HOOKS:
            hook = getattr(self, stage)
            if hook is not None and not callable(hook):
                raise ConfigurationError(f"{stage} must be callable")
        if type(self.max_regenerations) is not int or self.max_regenerations < 0:
            raise ConfigurationError("max_regenerations must be a nonnegative integer")
        if self.approval is not None and not isinstance(self.approval, ApprovalPolicy):
            raise ConfigurationError("approval must be an ApprovalPolicy")
        if self.resume_context is not None and (
            self.approval is None
            or not isinstance(self.resume_context, ResumeContextPolicy)
        ):
            raise ConfigurationError("resume_context requires approval and a policy")
        if type(self.allow_replan) is not bool:
            raise ConfigurationError("allow_replan must be a bool")

    def descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "hooks": [key for key in _HOOKS if getattr(self, key) is not None],
            "max_regenerations": self.max_regenerations,
            "allow_replan": self.allow_replan,
            **(
                {
                    "resume_context": {
                        "name": self.resume_context.name,
                        "version": self.resume_context.version,
                    }
                }
                if self.resume_context
                else {}
            ),
            **(
                {
                    "approval": {
                        "tools": list(self.approval.tools),
                        "ttl_seconds": self.approval.ttl_seconds,
                    }
                }
                if self.approval
                else {}
            ),
        }

    async def check(
        self,
        run: RunContext,
        stage: str,
        value: Any,
        phase: str,
        attempt: int = 1,
    ) -> None:
        if run.policy_failure is not None:
            raise run.policy_failure
        hook = getattr(self, stage)
        if hook is None:
            return
        context = PolicyContext(
            run.run_id, run.request.session_id, stage, phase, attempt
        )
        try:
            await _evaluate(hook, value, context)
        except (ResultRejectedError, ValidatorExecutionError) as exc:
            # Optional model consumers may catch exceptions and fall back.
            # A policy denial still terminates the enclosing run.
            failure = exc
            if isinstance(exc, ResultRejectedError) and exc.decision.action not in (
                ValidationAction.STOP,
                ValidationAction.REVIEW,
            ):
                failure = ValidatorExecutionError("invalid hook action")
            run.policy_failure = failure
            raise failure from None


async def _evaluate(check: PolicyCheck, value: Any, context: Any) -> None:
    try:
        candidate = deepcopy(value)
        if inspect.iscoroutinefunction(check):
            accepted = await check(candidate, context)
        else:
            accepted = await asyncio.to_thread(check, candidate, context)
            if inspect.isawaitable(accepted):
                accepted = await accepted
    except Exception:
        raise ValidatorExecutionError("application check failed") from None
    if type(accepted) is bool:
        accepted = ValidationResult(accepted)
    if type(accepted) is not ValidationResult:
        raise ValidatorExecutionError("invalid check result")
    if not accepted.passed:
        raise ResultRejectedError("result rejected", accepted)


@dataclass(frozen=True, slots=True)
class ToolCalledExactlyOnce:
    """Require one successful logical call and reject duplicate requests."""

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigurationError("a required tool needs a name")


@dataclass(frozen=True, slots=True)
class ResultValidationContext:
    """Read-only request identity for looking up application-owned evidence."""

    run_id: str
    session_id: str
    input: str
    successful_tools: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResultValidator:
    """Version the rule whenever its logic or business thresholds change."""

    name: str
    version: str
    check: PolicyCheck = field(repr=False)

    def __post_init__(self) -> None:
        for value in (self.name, self.version):
            if not isinstance(value, str) or not re.fullmatch(
                r"[A-Za-z0-9_.-]{1,128}", value
            ):
                raise ConfigurationError("validator name and version need stable IDs")
        if not callable(self.check):
            raise ConfigurationError("validator check must be callable")

    async def evaluate(self, output: Any, context: ResultValidationContext) -> None:
        await _evaluate(self.check, output, context)


@dataclass(frozen=True, slots=True)
class ResultContract:
    """Immutable settings. The application owns the underlying business data."""

    requirements: tuple[ToolCalledExactlyOnce, ...] = ()
    validators: tuple[ResultValidator, ...] = ()
    policy: ExecutionPolicy | None = None
    outcome_only: bool = False

    def __post_init__(self) -> None:
        if self.policy is not None and not isinstance(self.policy, ExecutionPolicy):
            raise ConfigurationError("execution_policy must be an ExecutionPolicy")
        for entries, kind in (
            (self.requirements, ToolCalledExactlyOnce),
            (self.validators, ResultValidator),
        ):
            if not all(isinstance(entry, kind) for entry in entries):
                raise ConfigurationError(f"expected {kind.__name__}")
            if len({entry.name for entry in entries}) != len(entries):
                raise ConfigurationError(f"duplicate {kind.__name__} name")

    @property
    def enabled(self) -> bool:
        return bool(self.requirements or self.validators or self.policy)

    def descriptor(self) -> dict[str, Any]:
        return {
            **({"policy": self.policy.descriptor()} if self.policy else {}),
            **({"outcome_only": True} if self.outcome_only else {}),
            "tools_exactly_once": sorted(rule.name for rule in self.requirements),
            "validators": [
                {"name": rule.name, "version": rule.version} for rule in self.validators
            ],
        }

    def regenerate(self, run: RunContext, error: ResultRejectedError) -> bool:
        if not self.policy or error.decision.action is not ValidationAction.REGENERATE:
            return False
        used = run.policy_state.get("_moduagent_regenerations", 0)
        if used >= self.policy.max_regenerations:
            return False
        run.policy_state["_moduagent_regenerations"] = used + 1
        return True

    def before_batch(
        self, run: RunContext, names: Iterable[str], *, reserve: bool = True
    ) -> None:
        if not self.requirements:
            return
        requested = tuple(names)
        status = run.policy_state.get(_TOOL_STATUS, {})
        pending = []
        for rule in self.requirements:
            count = requested.count(rule.name)
            if count > 1 or (count and rule.name in status):
                raise ToolRequirementError("duplicate required tool")
            if count:
                pending.append(rule.name)
        if reserve:
            status.update(dict.fromkeys(pending, False))
            run.policy_state[_TOOL_STATUS] = status

    def after_batch(self, run: RunContext, outcome: ToolBatchOutcome) -> None:
        if self.validators:
            successful = run.policy_state.setdefault(_SUCCEEDED, [])
            successful.extend(
                result.tool_name for result in outcome.results if result.success
            )
        if not self.requirements:
            return
        status = run.policy_state[_TOOL_STATUS]
        for call, result in zip(outcome.calls, outcome.results):
            if call.name in status:
                status[call.name] = result.success

    def require_tools(self, state: Mapping[str, Any]) -> None:
        status = state.get(_TOOL_STATUS, {})
        if any(status.get(rule.name) is not True for rule in self.requirements):
            raise ToolRequirementError("required tool did not succeed exactly once")

    async def validate(self, run: RunContext, output: Any) -> None:
        if not self.enabled:
            return
        if run.policy_failure is not None:
            raise run.policy_failure
        self.require_tools(run.policy_state)
        context = ResultValidationContext(
            run.run_id,
            run.request.session_id,
            run.request.input,
            tuple(run.policy_state.get(_SUCCEEDED, ())),
        )
        for validator in self.validators:
            await validator.evaluate(output, context)
        run.policy_state[_ACCEPTED] = True

    def verify_replay(self, state: Mapping[str, Any]) -> None:
        if self.enabled:
            self.require_tools(state)
            if state.get(_ACCEPTED) is not True:
                raise ResultRejectedError("missing result acceptance")
