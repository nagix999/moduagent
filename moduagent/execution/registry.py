"""Application-owned execution factories, keyed by durable engine ID."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from moduagent.execution.base import ExecutionEngine


BUILTIN_ENGINE_IDS = frozenset({"standard", "plan"})


class ExecutionRegistry:
    """Explicit, local engine factories. No imports or global registration."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], ExecutionEngine[Any]]] = {}

    def register(
        self,
        engine_id: str,
        factory: Callable[[], ExecutionEngine[Any]],
    ) -> None:
        """Register a factory that creates one engine per Agent."""
        if not isinstance(engine_id, str):
            raise TypeError("engine_id must be a string")
        if not engine_id or engine_id != engine_id.strip():
            raise ValueError("engine_id must be nonempty without surrounding spaces")
        if engine_id in BUILTIN_ENGINE_IDS:
            raise ValueError(f"execution engine_id {engine_id!r} is reserved")
        if engine_id in self._factories:
            raise ValueError(f"execution engine_id {engine_id!r} already registered")
        if not callable(factory):
            raise TypeError("execution factory must be callable")
        self._factories[engine_id] = factory

    def create(self, engine_id: str) -> ExecutionEngine[Any]:
        """Resolve the ID before Agent composition validates the full descriptor."""
        factory = self._factories.get(engine_id)
        if factory is None:
            raise ValueError(f"unknown execution engine_id {engine_id!r}")
        engine = factory()
        if not isinstance(engine, ExecutionEngine):
            raise TypeError("execution factory must return an ExecutionEngine")
        if engine.engine_id != engine_id:
            raise ValueError("execution factory returned a different engine_id")
        return engine
