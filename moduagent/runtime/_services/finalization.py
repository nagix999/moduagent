"""Output validation and staged final answer publication."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from moduagent.errors import ExecutionInvariantError, OutputValidationError
from moduagent.execution._model_turn import model_turn, validated_deltas
from moduagent.execution.base import EngineContext, FinalizationResult, _ModelInvoker
from moduagent.messages import Message, MessageRole
from moduagent.models import (
    ModelOutputIncompleteError,
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
)
from moduagent.output import OutputCodec
from moduagent.output.replay import public_response
from moduagent.runtime._services.events import ServiceEvents
from moduagent.runtime.context import RunContext
from moduagent.runtime.events import AgentEvent, EventType, EventVisibility


_RUN_ID_METADATA_KEY = "moduagent.run_id"
_PUBLIC_FINAL_METADATA_KEY = "moduagent.public_final"


@dataclass(slots=True)
class FinalizationService:
    """Validate answers and keep conversation writes ahead of staged emission."""

    codec: OutputCodec
    models: _ModelInvoker
    events: ServiceEvents
    persist_messages: Callable[[RunContext], Awaitable[None]]

    def output_schema(
        self,
        context: EngineContext,
    ) -> Mapping[str, Any] | None:
        schema = self.codec.schema()
        return None if schema is None else dict(schema)

    def decode_output(
        self,
        context: EngineContext,
        response: ModelResponse,
    ) -> Any:
        try:
            return self.codec.decode(response)
        except OutputValidationError:
            raise
        except Exception as exc:
            raise OutputValidationError("output validation failed") from exc

    async def finalize(
        self,
        context: EngineContext,
        request: ModelRequest,
        *,
        phase: str,
    ) -> FinalizationResult:
        await self.events.defer_event(
            context,
            AgentEvent(
                EventType.FINALIZATION_STARTED,
                context.run.run_id,
                {"phase": phase},
                visibility=EventVisibility.INTERNAL,
            ),
        )
        turn = await model_turn(context, self.models, request, phase=phase)
        response = turn.response
        if response.tool_calls or response.message.tool_calls:
            raise ModelProtocolError("finalization returned tool calls")
        finish_reason = (response.finish_reason or "").lower()
        if finish_reason in {"timeout", "length", "max_tokens"}:
            raise ModelOutputIncompleteError(finish_reason)
        output = self.decode_output(context, response)
        content = response.message.content
        if content is None or not str(content).strip():
            raise ModelProtocolError("finalization response is empty")
        await context.result_contract.validate(context.run, output)
        if context.structured_output or context.public_encoder is not None:
            response = public_response(response, output, context.public_encoder)
            content = response.message.content
        finalized = FinalizationResult(
            response=response,
            output=output,
            content=str(content),
            buffered_deltas=turn.buffered_deltas,
        )
        await self.events.defer_event(
            context,
            AgentEvent(
                EventType.FINALIZATION_COMPLETED,
                context.run.run_id,
                {
                    "phase": phase,
                    "persisted": False,
                },
                visibility=EventVisibility.INTERNAL,
            ),
        )
        return finalized

    async def persist_finalization(
        self,
        context: EngineContext,
        finalized: FinalizationResult,
    ) -> FinalizationResult:
        """Durably store one public final response before Engine emission.

        The Engine checkpoints the generated response first, calls this
        operation, and then checkpoints its persisted marker. Message identity
        makes resume and repeated persistence attempts idempotent.
        """

        if not isinstance(finalized, FinalizationResult):
            raise TypeError("finalized must be a FinalizationResult")
        if finalized.persisted:
            return finalized
        exists = any(
            message.role is MessageRole.ASSISTANT
            and message.metadata.get(_RUN_ID_METADATA_KEY) == context.run.run_id
            and message.metadata.get(_PUBLIC_FINAL_METADATA_KEY) is True
            for message in context.run.messages
        )
        if not exists:
            context.run.add_message(
                Message.assistant(
                    finalized.content,
                    metadata={
                        _RUN_ID_METADATA_KEY: context.run.run_id,
                        _PUBLIC_FINAL_METADATA_KEY: True,
                    },
                )
            )
        await self.persist_messages(context.run)
        return replace(finalized, persisted=True)

    async def emit_finalization(
        self,
        context: EngineContext,
        finalized: FinalizationResult,
        *,
        phase: str,
    ) -> None:
        if not isinstance(finalized, FinalizationResult):
            raise TypeError("finalized must be a FinalizationResult")
        if not finalized.persisted:
            raise ExecutionInvariantError(
                "finalization must be persisted before public emission"
            )
        if not context.stream_model:
            return
        for value in validated_deltas(finalized.content, finalized.buffered_deltas):
            await self.events.defer_event(
                context,
                AgentEvent(
                    EventType.FINAL_DELTA,
                    context.run.run_id,
                    {"phase": phase, "delta": value},
                    visibility=EventVisibility.PUBLIC,
                ),
            )
