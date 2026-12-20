"""Shared model and tool failure recording."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from moduagent.execution.base import EngineContext
from moduagent.observability import DiagnosticReporter


def current_step_id(context: EngineContext) -> str | None:
    state = context.run.execution_state
    step_id = getattr(state, "current_step_id", None)
    step_execution = getattr(state, "step_execution", None)
    if step_execution is not None:
        step_id = getattr(step_execution, "current_step_id", step_id)
    return step_id if isinstance(step_id, str) and step_id else None


@dataclass(slots=True)
class FailureRecorder:
    reporter: DiagnosticReporter | None

    async def capture(
        self,
        context: EngineContext,
        exception: BaseException,
        *,
        component: str,
        operation: str,
        phase: str | None,
        attempt: int | None,
        category: str,
        code: str,
        retryable: bool,
        terminal: bool,
        step_id: str | None = None,
        call_id: str | None = None,
        tool_name: str | None = None,
        set_primary: bool = True,
    ) -> str | None:
        """Capture a sanitized failure without letting observability alter a run."""

        if set_primary:
            self.record_primary(
                context,
                component=component,
                operation=operation,
                phase=phase,
                step_id=step_id,
                attempt=attempt,
                category=category,
                code=code,
                retryable=retryable,
                preserve_failure_id=False,
            )
        reporter = self.reporter
        capture = getattr(reporter, "capture_exception", None)
        if not callable(capture):
            return None
        try:
            failure_id = await capture(
                exception=exception,
                run_id=context.run.run_id,
                component=component,
                operation=operation,
                phase=phase,
                step_id=step_id,
                call_id=call_id,
                tool_name=tool_name,
                attempt=attempt,
                category=category,
                code=code,
                retryable=retryable,
                terminal=terminal,
            )
        except Exception:
            return None
        if isinstance(failure_id, str) and failure_id:
            if not set_primary:
                return failure_id
            context.run.primary_failure = {
                **dict(context.run.primary_failure or {}),
                "failure_id": failure_id,
            }
            return failure_id
        return None

    @staticmethod
    def record_primary(
        context: EngineContext,
        *,
        component: str,
        operation: str,
        phase: str | None,
        step_id: str | None,
        attempt: int | None,
        category: str,
        code: str,
        retryable: bool,
        preserve_failure_id: bool = True,
    ) -> None:
        existing = context.run.primary_failure
        failure_id = (
            existing.get("failure_id")
            if preserve_failure_id and isinstance(existing, Mapping)
            else None
        )
        context.run.primary_failure = {
            **(
                {"failure_id": failure_id}
                if isinstance(failure_id, str) and failure_id
                else {}
            ),
            "component": component,
            "operation": operation,
            **({} if phase is None else {"phase": phase}),
            **({} if step_id is None else {"step_id": step_id}),
            **({} if attempt is None else {"attempt": attempt}),
            "category": category,
            "code": code,
            "retryable": retryable,
        }
