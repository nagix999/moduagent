"""Best-effort recording of model, tool and terminal failures."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from moduagent.errors import OutputValidationError
from moduagent.execution.base import EngineContext
from moduagent.observability import DiagnosticReporter
from moduagent.output import OutputCodec
from moduagent.runtime._failures import (
    ExceptionDetails,
    diagnostic_location,
    project_primary_failure,
)
from moduagent.runtime.context import RunContext


def current_step_id(context: EngineContext) -> str | None:
    return diagnostic_location(context.run)[1]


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

    async def flush(self, run_id: str) -> None:
        await self._notify("flush_run", run_id)

    async def close(self, run_id: str) -> None:
        await self.flush(run_id)
        await self._notify("clear_run", run_id)

    async def _notify(self, method: str, run_id: str) -> None:
        try:
            callback = getattr(self.reporter, method, None)
            if callable(callback):
                result = callback(run_id)
                if inspect.isawaitable(result):
                    await result
        except Exception:
            pass

    async def capture_terminal(
        self,
        context: RunContext,
        error: Exception,
        details: ExceptionDetails,
        codec: OutputCodec,
    ) -> Mapping[str, Any]:
        existing = project_primary_failure(context.primary_failure)
        if existing.get("failure_id"):
            return existing

        reporter = self.reporter
        capture = getattr(reporter, "capture_exception", None)
        if not callable(capture):
            return existing

        default_phase, default_step_id, default_attempt = diagnostic_location(context)
        component = str(existing.get("component", details.component))
        operation = str(existing.get("operation", details.operation))
        phase = existing.get("phase", default_phase)
        step_id = existing.get("step_id", default_step_id)
        attempt = existing.get("attempt", default_attempt)
        summary = {
            "category": existing.get("category", details.category),
            "code": existing.get("code", details.code),
            "retryable": existing.get("retryable", details.retryable),
        }
        capture_options: dict[str, Any] = {}
        if isinstance(error, OutputValidationError):
            validation_fields = self._output_validation_fields(codec)
            if validation_fields:
                capture_options["validation_fields"] = validation_fields
        try:
            failure_id = await capture(
                exception=error,
                run_id=context.run_id,
                component=component,
                operation=operation,
                phase=phase,
                step_id=step_id,
                attempt=attempt,
                category=str(summary["category"]),
                code=str(summary["code"]),
                retryable=bool(summary["retryable"]),
                terminal=True,
                **capture_options,
            )
        except Exception:
            return existing
        if not isinstance(failure_id, str) or not failure_id:
            return existing

        captured = project_primary_failure(
            {
                **existing,
                "failure_id": failure_id,
                "component": component,
                "operation": operation,
                **({} if phase is None else {"phase": phase}),
                **({} if step_id is None else {"step_id": step_id}),
                **({} if attempt is None else {"attempt": attempt}),
                "category": summary["category"],
                "code": summary["code"],
                "retryable": summary["retryable"],
            }
        )
        if "failure_id" not in captured:
            return existing
        return captured

    @staticmethod
    def _output_validation_fields(codec: OutputCodec) -> frozenset[str]:
        try:
            schema = codec.schema()
        except Exception:
            return frozenset()
        if not isinstance(schema, Mapping):
            return frozenset()

        fields: set[str] = set()
        pending: list[Any] = [schema]
        seen: set[int] = set()
        while pending and len(seen) < 1024 and len(fields) < 1024:
            value = pending.pop()
            identity = id(value)
            if identity in seen:
                continue
            seen.add(identity)
            if isinstance(value, Mapping):
                properties = value.get("properties")
                if isinstance(properties, Mapping):
                    fields.update(
                        str(name)[:256] for name in properties if isinstance(name, str)
                    )
                pending.extend(value.values())
            elif isinstance(value, (list, tuple)):
                pending.extend(value)
        return frozenset(fields)
