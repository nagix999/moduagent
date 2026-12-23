"""Offline model and tool doubles. Requests and arguments are never recorded."""

from __future__ import annotations

import inspect
from collections import deque
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel, ConfigDict

from moduagent.messages import Message, ToolCall
from moduagent.models import ModelCapabilities, ModelChunk, ModelRequest, ModelResponse
from moduagent.runtime.events import AgentEvent, EventType
from moduagent.tools.function import FunctionTool, UncertainOutcome


class _Script:
    def __init__(self, steps: tuple[Any, ...]) -> None:
        self._steps = deque(steps)
        self.calls = 0
        self._extra = 0

    async def next(self, value: Any) -> Any:
        self.calls += 1
        if not self._steps:
            self._extra += 1
            raise AssertionError("unexpected call after end of script")
        step = self._steps.popleft()
        if isinstance(step, Exception):
            raise step
        output = step(value) if callable(step) else step
        return await output if inspect.isawaitable(output) else output

    def assert_exhausted(self) -> None:
        if self._extra or self._steps:
            raise AssertionError(
                f"{len(self._steps)} unused steps, {self._extra} extra calls"
            )


class ScriptedModel:
    """Supply text, ToolCall, ModelResponse, exception or request callback per turn."""

    def __init__(
        self, *steps: Any, streaming: bool = True, chunk_size: int = 8
    ) -> None:
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self.capabilities = ModelCapabilities(streaming=streaming)
        self.chunk_size = chunk_size
        self._script = _Script(steps)

    @property
    def calls(self) -> int:
        return self._script.calls

    def assert_exhausted(self) -> None:
        self._script.assert_exhausted()

    async def complete(self, request: ModelRequest) -> ModelResponse:
        step = await self._script.next(request)
        if isinstance(step, ModelResponse):
            return step
        if isinstance(step, ToolCall):
            return ModelResponse(
                Message.assistant(None, (step,)), finish_reason="tool_calls"
            )
        if isinstance(step, str):
            return ModelResponse(Message.assistant(step), finish_reason="stop")
        raise TypeError("invalid scripted model response")

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelChunk]:
        response = await self.complete(request)
        text = response.message.content or ""
        for start in range(0, len(text), self.chunk_size):
            yield ModelChunk(delta=text[start : start + self.chunk_size])
        yield ModelChunk(response=response)


class _EmptyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScriptedTool(FunctionTool):
    """A typed local tool. Callbacks receive the validated argument dictionary."""

    def __init__(
        self,
        name: str,
        *steps: Any,
        input_model: type[BaseModel] = _EmptyInput,
        side_effect_level: str = "none",
        uncertain_outcome: UncertainOutcome | None = None,
    ) -> None:
        self._script = _Script(steps)

        async def invoke(**arguments: Any) -> Any:
            return await self._script.next(arguments)

        super().__init__(
            invoke,
            name=name,
            description="Offline scripted tool",
            input_model=input_model,
            side_effect_level=side_effect_level,
            uncertain_outcome=uncertain_outcome,
        )

    @property
    def calls(self) -> int:
        return self._script.calls

    def assert_exhausted(self) -> None:
        self._script.assert_exhausted()


class EventRecorder:
    """Use one sink per scenario. Only event types are retained."""

    def __init__(self) -> None:
        self._events: list[EventType] = []

    async def publish(self, event: AgentEvent) -> None:
        self._events.append(event.type)

    @property
    def events(self) -> tuple[EventType, ...]:
        return tuple(self._events)

    def assert_order(self, *expected: EventType) -> None:
        remaining = iter(self._events)
        for event in expected:
            if event not in remaining:
                raise AssertionError(f"expected next event of type {event.value}")

    def assert_count(self, event: EventType, count: int) -> None:
        actual = self._events.count(event)
        if actual != count:
            raise AssertionError(f"expected {count} {event.value} events, got {actual}")
