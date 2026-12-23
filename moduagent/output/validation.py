"""Opt-in checks between decoding a candidate and publishing an answer."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from moduagent.errors import ConfigurationError, OutputValidationError

if TYPE_CHECKING:
    from moduagent.runtime.context import RunContext
    from moduagent.tools import ToolBatchOutcome

_TOOL_STATUS = "_moduagent_required_tools"
_SUCCEEDED = "_moduagent_successful_tools"
_ACCEPTED = "_moduagent_result_accepted"


class ToolRequirementError(OutputValidationError):
    """A required Tool was missing, repeated or unsuccessful."""


class ResultRejectedError(OutputValidationError):
    """A business rule rejected the decoded result."""


class ValidatorExecutionError(OutputValidationError):
    """The application check raised or returned a non-boolean value."""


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
    check: Callable[[Any, ResultValidationContext], bool | Awaitable[bool]] = field(
        repr=False
    )

    def __post_init__(self) -> None:
        for value in (self.name, self.version):
            if not isinstance(value, str) or not re.fullmatch(
                r"[A-Za-z0-9_.-]{1,128}", value
            ):
                raise ConfigurationError("validator name and version need stable IDs")
        if not callable(self.check):
            raise ConfigurationError("validator check must be callable")

    async def evaluate(self, output: Any, context: ResultValidationContext) -> None:
        try:
            candidate = deepcopy(output)
            if inspect.iscoroutinefunction(self.check):
                accepted = await self.check(candidate, context)
            else:
                accepted = await asyncio.to_thread(self.check, candidate, context)
                if inspect.isawaitable(accepted):
                    accepted = await accepted
        except Exception:
            # Keep application exceptions, candidate text and evidence private.
            raise ValidatorExecutionError("result validator failed") from None
        if accepted is False:
            raise ResultRejectedError("result rejected")
        if accepted is not True:
            raise ValidatorExecutionError("result validator must return a bool")


@dataclass(frozen=True, slots=True)
class ResultContract:
    """Immutable configuration. Only the current run owns the evidence."""

    requirements: tuple[ToolCalledExactlyOnce, ...] = ()
    validators: tuple[ResultValidator, ...] = ()

    def __post_init__(self) -> None:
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
        return bool(self.requirements or self.validators)

    def descriptor(self) -> dict[str, Any]:
        return {
            "tools_exactly_once": sorted(rule.name for rule in self.requirements),
            "validators": [
                {"name": rule.name, "version": rule.version} for rule in self.validators
            ],
        }

    def before_batch(self, run: RunContext, names: Iterable[str]) -> None:
        if not self.requirements:
            return
        requested = tuple(names)
        status = run.policy_state.setdefault(_TOOL_STATUS, {})
        pending = []
        for rule in self.requirements:
            count = requested.count(rule.name)
            if count > 1 or (count and rule.name in status):
                raise ToolRequirementError("duplicate required tool")
            if count:
                pending.append(rule.name)
        status.update(dict.fromkeys(pending, False))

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
