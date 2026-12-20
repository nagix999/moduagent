"""Run an offline word counter with python -m examples.registered_execution."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from typing import Any

from moduagent import (
    Agent,
    ExecutionRegistry,
    FinishReason,
    Message,
    ModelCapabilities,
    ModelRequest,
    ModelResponse,
)
from moduagent.execution import (
    CodecBackedEngine,
    EngineContext,
    EngineEmission,
    EngineOutcome,
    ExecutionServices,
)


class CountCodec:
    engine_id = "word-count"
    state_version = 1

    def encode(self, state: int) -> dict[str, int]:
        return {"count": state}

    def decode(self, payload: Mapping[str, Any]) -> int:
        count = payload.get("count")
        if type(count) is not int or count < 0:
            raise ValueError("invalid word count")
        return count

    def migrate(
        self, from_version: int, payload: Mapping[str, Any]
    ) -> dict[str, int]:
        raise ValueError(f"unsupported word-count state version {from_version}")


class WordCountEngine(CodecBackedEngine[int]):
    state_codec = CountCodec()
    engine_id = state_codec.engine_id
    state_version = state_codec.state_version

    async def initialize(
        self, context: EngineContext, services: ExecutionServices
    ) -> int:
        return len(context.run.request.input.split())

    async def execute(
        self, context: EngineContext, state: int, services: ExecutionServices
    ) -> AsyncIterator[EngineEmission]:
        message = Message.assistant(str(state))
        output = services.decode_output(context, ModelResponse(message))
        context.run.add_message(message)
        yield EngineEmission(
            outcome=EngineOutcome(FinishReason.COMPLETED, output=output)
        )


class OfflineModel:
    """Agent accepts a model, but this engine needs no provider calls."""

    capabilities = ModelCapabilities(streaming=False)

    async def complete(self, request: ModelRequest) -> ModelResponse:
        raise AssertionError("word-count must run offline")


def build_agent() -> Agent:
    registry = ExecutionRegistry()
    registry.register("word-count", WordCountEngine)
    return Agent.create(
        model=OfflineModel(),
        instructions="Count whitespace-separated words.",
        execution="word-count",
        execution_registry=registry,
    )


if __name__ == "__main__":
    print(asyncio.run(build_agent().ask("one two three")))
