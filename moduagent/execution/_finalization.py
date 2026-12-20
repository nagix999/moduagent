"""Shared final answer lifecycle. Engines own prompts and their state codecs."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from moduagent.execution.base import (
    DurableBoundary,
    EngineContext,
    ExecutionServices,
    FinalizationResult,
)
from moduagent.messages import Message
from moduagent.models import ModelRequest, ModelResponse


@dataclass(frozen=True, slots=True)
class FinalAnswer:
    """A view over engine state, never a second persisted representation."""

    content: str | None = None
    persisted: bool = False
    emitted: bool = False


SaveAnswer = Callable[[DurableBoundary, FinalAnswer], Awaitable[None]]


async def finalize_staged(
    context: EngineContext,
    services: ExecutionServices,
    *,
    previous: FinalAnswer,
    prepare: Callable[[], Awaitable[ModelRequest]],
    save: SaveAnswer,
) -> Any:
    """Generate once, make durable, then allow at most one public emission.

    Each save updates engine state *before* requesting the checkpoint. A failed
    write can therefore be retried by the coordinator's interruption handler.
    Never call prepare on replay: it can itself invoke memory and Skill models.
    """

    answer = previous
    if answer.content is None:
        await save(DurableBoundary.FINALIZATION_STARTED, answer)
        request = await prepare()
        result = await services.finalize(context, request, phase="finalize")
        answer = FinalAnswer(result.content)
        await save(DurableBoundary.FINALIZATION_RESPONSE, answer)
    else:
        response = ModelResponse(Message.assistant(answer.content))
        result = FinalizationResult(
            response=response,
            output=services.decode_output(context, response),
            content=answer.content,
            persisted=answer.persisted,
        )

    if not answer.persisted:
        result = await services.persist_finalization(context, result)
        if result.content != answer.content or not result.persisted:
            raise RuntimeError("finalization persistence did not confirm the response")
        answer = replace(answer, persisted=True)
        await save(DurableBoundary.FINALIZATION_PERSISTED, answer)

    if not answer.emitted:
        answer = replace(answer, emitted=True)
        await save(DurableBoundary.FINALIZATION_EMITTED, answer)
        await services.emit_finalization(context, result, phase="finalize")
    return result.output
