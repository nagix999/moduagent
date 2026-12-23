"""Application-owned references for reconstructing model context after a pause."""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from moduagent.errors import ConfigurationError
from moduagent.messages import Message


@dataclass(frozen=True, slots=True)
class ResumeContext:
    run_id: str
    session_id: str
    previous_ref: str | None = field(default=None, repr=False)
    tool_messages: tuple[Message, ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class ResumeContextPolicy:
    """Capture a private application reference, then resolve it before execution."""

    name: str
    version: str
    capture: Callable[[ResumeContext], str | Awaitable[str]] = field(repr=False)
    restore: Callable[[str, ResumeContext], str | Awaitable[str]] = field(repr=False)

    def __post_init__(self) -> None:
        for value in (self.name, self.version):
            if not _identifier(value):
                raise ConfigurationError("resume context requires stable IDs")
        if not callable(self.capture) or not callable(self.restore):
            raise ConfigurationError("resume context requires capture and restore")

    async def reference(self, context: ResumeContext) -> str:
        ref = self.capture(context)
        if inspect.isawaitable(ref):
            ref = await ref
        if not _identifier(ref):
            raise ValueError("invalid resume context reference")
        return ref

    async def resolve(self, ref: str, context: ResumeContext) -> str:
        if not _identifier(ref):
            raise ValueError("invalid resume context reference")
        text = self.restore(ref, context)
        if inspect.isawaitable(text):
            text = await text
        if not isinstance(text, str) or not text.strip():
            raise ValueError("missing resume context")
        return text


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(
        re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value)
    )
