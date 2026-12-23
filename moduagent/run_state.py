"""Read-only, content-free view of a checkpoint for its owning application."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from moduagent.reconciliation import OutcomeCheck, ToolOutcome, check_tool_outcomes


@dataclass(frozen=True, slots=True)
class RunStatusView:
    """A point-in-time observation. It never grants permission to resume."""

    run_id: str
    status: str
    resume_safety: str
    recovery_action: str
    model_turns: int
    tool_calls: int
    approval_id: str | None = field(default=None, repr=False)
    approval_status: str | None = None
    reconciliation_keys: tuple[str, ...] = field(default=(), repr=False)

    @property
    def can_resume(self) -> bool:
        return self.recovery_action == "RESUME"

    @property
    def requires_reconciliation(self) -> bool:
        return self.recovery_action == "RECONCILE"

    async def check_tool_outcomes(
        self, lookup: Callable[[str], Awaitable[ToolOutcome]]
    ) -> tuple[OutcomeCheck, ...]:
        return await check_tool_outcomes(self, lookup)


def checkpoint_action(
    safety: str,
    *,
    approval: str | None,
    attempted: bool,
    completed: bool,
    review: bool = False,
) -> str:
    if approval in {"rejected", "invalidated", "expired"}:
        return "STOP"
    if approval == "consumed":
        return "RECONCILE"
    if safety in {"resumable", "terminal"}:
        if approval == "pending":
            return "AWAIT_APPROVAL"
        if completed:
            return "STOP"
        return "RESUME"
    if attempted:
        return "RECONCILE"
    if review or safety == "manual_required":
        return "MANUAL_REVIEW"
    return "STOP"
