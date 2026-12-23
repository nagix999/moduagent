"""Read-only, content-free view of a checkpoint for its owning application."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from moduagent.reconciliation import OutcomeCheck, ToolOutcome, check_tool_outcomes

if TYPE_CHECKING:
    from moduagent.persistence import RunCheckpoint, RunSnapshot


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


def normalize_resume_safety(
    snapshot: RunSnapshot, checkpoint: RunCheckpoint
) -> RunSnapshot:
    """Normalize a validated legacy snapshot for inspection and resume."""
    # Older Plan workers could persist STEP_RESULT after a failed
    # revision. No reliable evidence remains that the write was settled.
    common = snapshot.common_state
    # Workers before 0.15 did not persist counters. A missing failure
    # counter alone cannot clear an interrupted write.
    counts = checkpoint.policy_state.get("_moduagent_tool_counts")
    has_outcomes = isinstance(counts, Mapping) and bool(counts.get("tool_successes"))
    if (
        snapshot.engine.engine_id == "plan"
        and snapshot.engine.state.get("phase") == "step_result"
        and common.status in {"failed", "cancelled"}
        and common.resume_safety == "resumable"
        and checkpoint.policy_state.get("_moduagent_outcome_keys")
        and (not has_outcomes or counts.get("tool_failures"))
    ):
        snapshot = replace(
            snapshot, common_state=replace(common, resume_safety="manual_required")
        )
    return snapshot


def recovery_action(
    *,
    resumable: bool,
    reconcile: bool,
    review: bool,
    retryable: bool = False,
) -> str:
    """Resolve competing actions for both terminal results and status queries."""
    if resumable:
        return "RESUME"
    if reconcile:
        return "RECONCILE"
    if review:
        return "MANUAL_REVIEW"
    if retryable:
        return "RETRY"
    return "STOP"


def checkpoint_action(
    safety: str,
    *,
    approval: str | None,
    attempted: bool,
    completed: bool,
    review: bool = False,
) -> str:
    if approval in {"rejected", "invalidated", "expired"}:
        # The decision applies only to the current batch.
        return recovery_action(resumable=False, reconcile=attempted, review=review)
    if approval == "consumed":
        return "RECONCILE"
    resumable = safety in {"resumable", "terminal"}
    if resumable and approval == "pending":
        return "AWAIT_APPROVAL"
    if resumable and completed:
        return "STOP"
    return recovery_action(
        resumable=resumable,
        reconcile=attempted,
        review=review or safety == "manual_required",
    )
