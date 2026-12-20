"""Prepare skill prompts and conversation memory for all model request paths."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

from moduagent.execution.base import EngineContext
from moduagent.memory import (
    ConversationMemoryPolicy,
    MemoryPhase,
    MemoryRequest,
    MemoryResult,
)
from moduagent.messages import Message, MessageRole
from moduagent.models import ModelRequest
from moduagent.runtime.context import RunContext
from moduagent.runtime.events import AgentEvent, EventType
from moduagent.skills.prompting import compose_skill_prompt
from moduagent.skills.tools import SKILL_RESOURCE_TOOL_NAMES


def normalize_skill_resource_messages(context: RunContext) -> None:
    replacements: dict[int, Message] = {}
    normalized: list[Message] = []
    for message in context.messages:
        ephemeral = (
            message.role is MessageRole.TOOL
            and message.name in SKILL_RESOURCE_TOOL_NAMES
        ) or (
            message.role is MessageRole.ASSISTANT
            and any(
                call.name in SKILL_RESOURCE_TOOL_NAMES
                for call in message.tool_calls
            )
        )
        if not ephemeral:
            normalized.append(message)
            continue
        replacement = replace(
            message,
            metadata={
                **dict(message.metadata),
                "moduagent.ephemeral": True,
            },
        )
        replacements[id(message)] = replacement
        normalized.append(replacement)
    if not replacements:
        return
    context.messages[:] = normalized
    context.new_messages[:] = [
        message
        for message in context.new_messages
        if id(message) not in replacements
    ]


def memory_phase(value: str) -> MemoryPhase:
    normalized = value.lower()
    aliases = {
        "act_tool": MemoryPhase.ACT,
        "replan": MemoryPhase.PLAN,
        "tool_recovery": MemoryPhase.ACT,
        "tool_repair": MemoryPhase.ACT,
    }
    if normalized in aliases:
        return aliases[normalized]
    return MemoryPhase(normalized)


@dataclass(slots=True)
class MemoryService:
    policy: ConversationMemoryPolicy
    within: Callable[
        [float, Callable[[], Awaitable[MemoryResult]]], Awaitable[MemoryResult]
    ]

    @staticmethod
    def with_model_options(
        context: EngineContext,
        request: ModelRequest,
        *,
        use_defaults: bool,
    ) -> ModelRequest:
        options = dict(context.config.model_options) if use_defaults else {}
        options.update(request.options)
        options.pop("tools", None)
        if not request.tools:
            options.pop("tool_choice", None)
            options.pop("parallel_tool_calls", None)
        return replace(request, options=options)

    async def prepare(
        self,
        context: RunContext,
        request: ModelRequest,
        *,
        phase: MemoryPhase,
        deadline: float,
        skill_phase: str | None = None,
        protected_from: int | None = None,
    ) -> tuple[ModelRequest, AgentEvent | None]:
        base_messages = tuple(request.messages)
        request = replace(
            request,
            messages=compose_skill_prompt(
                base_messages,
                context.skill_messages,
                phase=skill_phase,
            ),
        )
        insertion = 0
        while (
            insertion < len(base_messages)
            and base_messages[insertion].role is MessageRole.SYSTEM
        ):
            insertion += 1
        inserted_skills = len(request.messages) - len(base_messages)
        base_boundary = (
            context.current_run_start if protected_from is None else protected_from
        )
        protected_boundary = base_boundary + (
            inserted_skills if base_boundary >= insertion else 0
        )
        usage_before_memory = context.usage
        memory_started = asyncio.get_running_loop().time()
        memory_request = MemoryRequest(
            run_id=context.run_id,
            session_id=context.request.session_id,
            phase=phase,
            model_request=request,
            protected_from=protected_boundary,
            user_context=context.request.user_context,
            model_gateway=context.model_gateway,
        )
        memory = await self.within(
            deadline,
            lambda: self.policy.prepare(memory_request),
        )
        assemble_runtime_context = getattr(
            self.policy,
            "assemble_runtime_context",
            None,
        )
        if callable(assemble_runtime_context):
            memory = await self.within(
                deadline,
                lambda: assemble_runtime_context(memory_request, memory),
            )
        memory_duration_seconds = max(
            0.0,
            asyncio.get_running_loop().time() - memory_started,
        )
        if context.usage == usage_before_memory:
            context.usage = context.usage + memory.usage
        prepared = replace(request, messages=tuple(memory.messages))
        compacted = (
            prepared.messages != request.messages
            or memory.summarized_messages > 0
            or memory.dropped_messages > 0
        )
        if not compacted:
            return prepared, None

        data = dict(memory.metadata)
        data.update(
            {
                "phase": phase.value,
                "original_tokens": memory.original_tokens,
                "selected_tokens": memory.selected_tokens,
                "summarized_messages": memory.summarized_messages,
                "dropped_messages": memory.dropped_messages,
                "duration_seconds": memory_duration_seconds,
            }
        )
        event = AgentEvent(EventType.MEMORY_COMPACTED, context.run_id, data)
        return prepared, event
