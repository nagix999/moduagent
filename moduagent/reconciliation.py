"""Look up uncertain operations in application-owned records."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class _ReconciliationSource(Protocol):
    @property
    def recovery_action(self) -> str | None: ...

    @property
    def reconciliation_keys(self) -> tuple[str, ...]: ...


class ToolOutcome(str, Enum):
    APPLIED = "applied"
    NOT_APPLIED = "not_applied"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class OutcomeCheck:
    idempotency_key: str
    outcome: ToolOutcome


async def check_tool_outcomes(
    result: _ReconciliationSource, lookup: Callable[[str], Awaitable[ToolOutcome]]
) -> tuple[OutcomeCheck, ...]:
    """Query candidate operations without changing a run or retrying any tool."""
    if result.recovery_action != "RECONCILE" or not result.reconciliation_keys:
        raise ValueError("no tool operations available for reconciliation")
    checks = []
    for key in result.reconciliation_keys:
        status = await lookup(key)
        if not isinstance(status, ToolOutcome):
            raise TypeError("lookup must return a ToolOutcome")
        checks.append(OutcomeCheck(key, status))
    return tuple(checks)
