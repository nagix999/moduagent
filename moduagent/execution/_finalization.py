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
from moduagent.models import ModelRequest, ModelResponse
from moduagent.output.replay import (
    REPLAY_KEY,
    capture_fields,
    restore_response,
    verify_structured_replay,
)


def record_answer(context: EngineContext, response: ModelResponse) -> None:
    """Use the same replay contract at the direct and staged write barriers."""
    fields = context.output_replay_fields
    run = context.run
    run.policy_state.pop(REPLAY_KEY, None)
    if fields is None or response.message.content is None:
        run.metadata["_moduagent_resume_safety"] = "manual_required"
        return
    if fields:
        run.policy_state[REPLAY_KEY] = capture_fields(response, fields)
    run.metadata["_moduagent_resume_safety"] = "resumable"


def replay_answer(context: EngineContext, content: str) -> ModelResponse:
    context.result_contract.verify_replay(context.run.policy_state)
    return restore_response(
        content,
        context.output_replay_fields,
        context.run.policy_state.get(REPLAY_KEY, {}),
    )


def decode_replay(
    context: EngineContext, services: ExecutionServices, response: ModelResponse
) -> Any:
    output = services.decode_output(context, response)
    if context.structured_output:
        verify_structured_replay(output, response.message.content)
    return output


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
        context.result_contract.require_tools(context.run.policy_state)
        await save(DurableBoundary.FINALIZATION_STARTED, answer)
        request = await prepare()
        result = await services.finalize(context, request, phase="finalize")
        record_answer(context, result.response)
        answer = FinalAnswer(result.content)
        await save(DurableBoundary.FINALIZATION_RESPONSE, answer)
    else:
        response = replay_answer(context, answer.content)
        result = FinalizationResult(
            response=response,
            output=decode_replay(context, services, response),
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
