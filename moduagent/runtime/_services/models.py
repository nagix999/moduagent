"""Model invocation, retries, stream handling and usage accounting."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

from moduagent.errors import ModelInvocationError
from moduagent.execution.base import EngineContext
from moduagent.models import (
    ModelCapabilities,
    ModelChunk,
    ModelClient,
    ModelErrorClassification,
    ModelOutputIncompleteError,
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    classify_model_error,
    validate_request_capabilities,
)
from moduagent.output.validation import ResultRejectedError, ValidatorExecutionError
from moduagent.runtime._services.diagnostics import FailureRecorder, current_step_id
from moduagent.runtime._services.events import ServiceEvents
from moduagent.runtime._services.persistence import PersistenceService
from moduagent.runtime._services.progress import RunProgress
from moduagent.runtime.context import RunStatus
from moduagent.runtime.events import AgentEvent, EventType, EventVisibility
from moduagent.runtime.model_guard import ModelGuardSnapshot, ModelGuardTripped


@dataclass(slots=True)
class ModelService:
    """Run both main and auxiliary model calls through a common attempt policy."""

    model: ModelClient
    remaining: Callable[[], float]
    progress: RunProgress
    persistence: PersistenceService
    failures: FailureRecorder
    events: ServiceEvents

    async def _before_model_attempt(
        self, context: EngineContext, *, phase: str
    ) -> ModelGuardSnapshot:
        reservation = await self.progress.before_model(context, phase=phase)
        await self.persistence.before_model(context)
        return reservation

    async def request_model(
        self,
        context: EngineContext,
        request: ModelRequest,
        *,
        phase: str,
    ) -> ModelResponse:
        return await self.complete(
            context,
            self.model,
            request,
            phase=phase,
        )

    async def complete(
        self,
        context: EngineContext,
        model: ModelClient,
        request: ModelRequest,
        *,
        phase: str,
    ) -> ModelResponse:
        invocation = self._invoke(context, model, request, phase=phase, streaming=False)
        async with aclosing(invocation):
            chunk = await anext(invocation)
        if chunk.response is None:
            raise ModelProtocolError("model returned no response")
        return chunk.response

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
        return self._invoke(
            context,
            self.model,
            request,
            phase=phase,
            streaming=True,
            delta_event_type=delta_event_type,
            delta_visibility=delta_visibility,
            delta_data=delta_data,
        )

    async def _invoke(
        self,
        context: EngineContext,
        model: ModelClient,
        request: ModelRequest,
        *,
        phase: str,
        streaming: bool,
        delta_event_type: EventType | None = EventType.MODEL_DELTA,
        delta_visibility: EventVisibility = EventVisibility.PUBLIC,
        delta_data: Mapping[str, Any] | None = None,
    ) -> AsyncGenerator[ModelChunk, None]:
        """Apply one reservation, retry and validation policy to both transports."""

        if delta_event_type is not None and not isinstance(
            delta_event_type,
            EventType,
        ):
            raise TypeError("delta_event_type must be an EventType or None")
        if not isinstance(delta_visibility, EventVisibility):
            raise TypeError("delta_visibility must be an EventVisibility")
        if delta_data is not None and not isinstance(delta_data, Mapping):
            raise TypeError("delta_data must be a mapping or None")
        capabilities = getattr(model, "capabilities", None)
        if capabilities is None:
            capabilities = ModelCapabilities()
        if not isinstance(capabilities, ModelCapabilities):
            raise ModelInvocationError("model capabilities are invalid")
        if not capabilities.chat:
            raise ModelInvocationError("model does not support chat")
        streaming = (
            streaming
            and capabilities.streaming
            and callable(getattr(model, "stream", None))
        )
        try:
            validate_request_capabilities(request, capabilities, streaming=streaming)
        except Exception as exc:
            raise ModelInvocationError(
                "model request is incompatible with configured capabilities"
            ) from exc

        context.run.status = RunStatus.WAITING_FOR_MODEL
        for attempt in range(1, context.config.retry.max_attempts + 1):
            policy = context.result_contract.policy
            if policy is not None:
                await policy.check(context.run, "before_model", request, phase, attempt)
            guard_snapshot = await self._before_model_attempt(
                context,
                phase=phase,
            )
            await self._queue_model_started(
                context,
                request=request,
                attempt=attempt,
                phase=phase,
                model_turn=guard_snapshot.model_turns,
                streaming=streaming,
            )
            attempt_started = asyncio.get_running_loop().time()
            emitted_output = False
            try:
                if streaming:
                    iterator = model.stream(request).__aiter__()
                    response: ModelResponse | None = None
                    while True:
                        timeout = self.remaining()
                        try:
                            chunk = await asyncio.wait_for(
                                iterator.__anext__(),
                                timeout=timeout,
                            )
                        except StopAsyncIteration:
                            break
                        if not isinstance(chunk, ModelChunk):
                            raise ModelProtocolError(
                                "model stream must yield ModelChunk"
                            )
                        emitted_output = emitted_output or bool(chunk.delta)
                        if chunk.response is not None:
                            response = chunk.response
                        # An after-model policy must see the complete response
                        # before any intermediate text reaches event consumers.
                        if (
                            chunk.delta
                            and delta_event_type is not None
                            and (policy is None or policy.after_model is None)
                        ):
                            await self.events.defer_event(
                                context,
                                AgentEvent(
                                    delta_event_type,
                                    context.run.run_id,
                                    {
                                        **dict(delta_data or {}),
                                        "phase": phase,
                                        "delta": chunk.delta,
                                    },
                                    visibility=delta_visibility,
                                ),
                            )
                        yield chunk
                    if response is None:
                        raise ModelProtocolError(
                            "model stream ended without a final response"
                        )
                else:
                    timeout = self.remaining()
                    response = await asyncio.wait_for(
                        model.complete(request), timeout=timeout
                    )
                    if not isinstance(response, ModelResponse):
                        raise ModelProtocolError(
                            "model client must return ModelResponse"
                        )
                context.run.usage = context.run.usage + response.usage
                _require_complete_model_response(response)
                if policy is not None:
                    await policy.check(
                        context.run, "after_model", response, phase, attempt
                    )
                context.run.status = RunStatus.RUNNING
                await self._queue_model_completed(
                    context,
                    response=response,
                    attempt=attempt,
                    phase=phase,
                    model_turn=guard_snapshot.model_turns,
                    duration_seconds=max(
                        0.0,
                        asyncio.get_running_loop().time() - attempt_started,
                    ),
                )
                self.progress.observe_response(
                    context,
                    response,
                    phase=phase,
                )
                if not streaming:
                    yield ModelChunk(response=response)
                return
            except (
                asyncio.CancelledError,
                ResultRejectedError,
                ValidatorExecutionError,
            ):
                self.progress.abandon(context)
                raise
            except Exception as exc:
                self.progress.abandon(context)
                if isinstance(exc, ModelGuardTripped):
                    raise
                classification = classify_model_error(exc)
                retryable = classification.retryable and not emitted_output
                duration_seconds = max(
                    0.0,
                    asyncio.get_running_loop().time() - attempt_started,
                )
                terminal = not retryable or attempt >= context.config.retry.max_attempts
                await self._queue_model_failed(
                    context,
                    attempt=attempt,
                    phase=phase,
                    model_turn=guard_snapshot.model_turns,
                    duration_seconds=duration_seconds,
                    error=exc,
                    classification=classification,
                    retryable=retryable,
                    terminal=terminal,
                )
                if terminal:
                    await self.failures.capture(
                        context,
                        exc,
                        component="model",
                        operation="stream" if streaming else "complete",
                        phase=phase,
                        step_id=current_step_id(context),
                        attempt=attempt,
                        category=classification.category,
                        code=classification.code,
                        retryable=retryable,
                        terminal=True,
                        # Optional summary failures may be recovered by the
                        # memory policy. A protocol failure remains terminal.
                        set_primary=(
                            streaming
                            or phase != "memory_summary"
                            or classification.category == "model_protocol"
                        ),
                    )
                    if isinstance(exc, asyncio.TimeoutError):
                        raise
                    if isinstance(exc, ModelOutputIncompleteError):
                        raise
                    if classification.category == "model_protocol":
                        raise ModelProtocolError(
                            "model protocol response is invalid"
                        ) from exc
                    raise ModelInvocationError("model invocation failed") from exc
                await self._queue_retry_event(
                    context,
                    attempt=attempt,
                    phase=phase,
                    error=exc,
                    classification=classification,
                    model_turn=guard_snapshot.model_turns,
                    duration_seconds=duration_seconds,
                )
                delay = min(
                    context.config.retry.delay_for(attempt),
                    self.remaining(),
                )
                if delay:
                    await asyncio.sleep(delay)
        raise AssertionError("model retry loop ended unexpectedly")

    async def _queue_retry_event(
        self,
        context: EngineContext,
        *,
        attempt: int,
        phase: str,
        error: Exception,
        classification: ModelErrorClassification,
        model_turn: int,
        duration_seconds: float,
    ) -> None:
        event = AgentEvent(
            EventType.RETRY,
            context.run.run_id,
            {
                "operation": "model",
                "attempt": attempt,
                "phase": phase,
                "error": "model request failed",
                "error_type": type(error).__name__,
                "code": classification.code,
                "retryable": classification.retryable,
                "model_turn": model_turn,
                "duration_seconds": duration_seconds,
            },
        )
        await self.events.defer_event(context, event)

    async def _queue_model_started(
        self,
        context: EngineContext,
        *,
        request: ModelRequest,
        attempt: int,
        phase: str,
        model_turn: int,
        streaming: bool,
    ) -> None:
        await self.events.defer_event(
            context,
            AgentEvent(
                EventType.MODEL_STARTED,
                context.run.run_id,
                {
                    "step": context.run.step,
                    "attempt": attempt,
                    "model_turn": model_turn,
                    "phase": phase,
                    "message_count": len(request.messages),
                    "tool_count": len(request.tools),
                    "has_output_schema": request.output_schema is not None,
                    "streaming": streaming,
                },
                visibility=EventVisibility.INTERNAL,
            ),
        )

    async def _queue_model_failed(
        self,
        context: EngineContext,
        *,
        attempt: int,
        phase: str,
        model_turn: int,
        duration_seconds: float,
        error: Exception,
        classification: ModelErrorClassification,
        retryable: bool,
        terminal: bool,
    ) -> None:
        await self.events.defer_event(
            context,
            AgentEvent(
                EventType.MODEL_FAILED,
                context.run.run_id,
                {
                    "step": context.run.step,
                    "attempt": attempt,
                    "model_turn": model_turn,
                    "phase": phase,
                    "duration_seconds": duration_seconds,
                    "error_type": type(error).__name__,
                    "code": classification.code,
                    "retryable": retryable,
                    "terminal": terminal,
                },
                visibility=EventVisibility.INTERNAL,
            ),
        )

    async def _queue_model_completed(
        self,
        context: EngineContext,
        *,
        response: ModelResponse,
        attempt: int,
        phase: str,
        model_turn: int,
        duration_seconds: float,
    ) -> None:
        await self.events.defer_event(
            context,
            AgentEvent(
                EventType.MODEL_COMPLETED,
                context.run.run_id,
                {
                    "step": context.run.step,
                    "attempt": attempt,
                    "model_turn": model_turn,
                    "phase": phase,
                    "duration_seconds": duration_seconds,
                    "usage": response.usage,
                    "finish_reason": response.finish_reason,
                    "tool_call_count": len(
                        response.tool_calls or response.message.tool_calls
                    ),
                },
                visibility=EventVisibility.INTERNAL,
            ),
        )


def _require_complete_model_response(response: ModelResponse) -> None:
    """Reject a provider-truncated response before policy or output decoding."""

    finish_reason = (response.finish_reason or "").lower()
    if finish_reason in {"timeout", "length", "max_tokens"}:
        raise ModelOutputIncompleteError(finish_reason)
