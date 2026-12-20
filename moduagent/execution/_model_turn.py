"""Model invocation shared by built-in engines, independent of their policies."""

from __future__ import annotations

from dataclasses import dataclass

from moduagent.execution.base import EngineContext, ExecutionServices
from moduagent.models import ModelProtocolError, ModelRequest, ModelResponse
from moduagent.runtime.events import EventType, EventVisibility


@dataclass(frozen=True, slots=True)
class ModelTurn:
    response: ModelResponse
    buffered_deltas: tuple[str, ...] = ()


def validated_deltas(content: str, chunks: tuple[str, ...]) -> tuple[str, ...]:
    """Never substitute a mismatched provider transcript for accepted text."""

    return chunks if chunks and "".join(chunks) == content else (content,)


async def model_turn(
    context: EngineContext,
    services: ExecutionServices,
    request: ModelRequest,
    *,
    phase: str,
    internal_event: EventType | None = None,
) -> ModelTurn:
    """Stream internal events live. Buffer candidate output until accepted."""

    if not context.stream_model:
        return ModelTurn(await services.request_model(context, request, phase=phase))

    response = None
    deltas: list[str] = []
    async for chunk in services.stream_model(
        context,
        request,
        phase=phase,
        delta_event_type=internal_event,
        delta_visibility=EventVisibility.INTERNAL,
        delta_data={"step": context.run.step},
    ):
        if internal_event is None and chunk.delta:
            deltas.append(chunk.delta)
        if chunk.response is not None:
            response = chunk.response
    if response is None:
        raise ModelProtocolError("model invocation ended without a response")
    return ModelTurn(response, tuple(deltas))
