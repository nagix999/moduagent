"""Parent and child run binding, shared budget and delegated resume checks."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from moduagent.errors import ConfigurationError, StateMigrationError
from moduagent.runtime.context import RunContext, RunRequest, RunStatus

if TYPE_CHECKING:
    from moduagent.delegation import DelegatedAgentTool
    from moduagent.persistence import RunSnapshot


def _limit_deadline(deadline: float, absolute: datetime) -> float:
    remaining = max(0.0, (absolute - datetime.now(timezone.utc)).total_seconds())
    return min(deadline, asyncio.get_running_loop().time() + remaining)


def run_deadlines(
    request: RunRequest, *, started_at: float, timeout: float
) -> tuple[float, datetime]:
    """Keep the local monotonic deadline and the shared UTC deadline in sync."""

    deadline = started_at + timeout
    remaining = max(0.0, deadline - asyncio.get_running_loop().time())
    absolute = datetime.now(timezone.utc) + timedelta(seconds=remaining)
    incoming = getattr(request.delegation_context, "absolute_deadline", None)
    if isinstance(incoming, datetime):
        if incoming.tzinfo is None:
            raise ValueError("delegation absolute_deadline must be timezone-aware")
        absolute = min(absolute, incoming.astimezone(timezone.utc))
        deadline = _limit_deadline(deadline, absolute)
    return deadline, absolute


def group_deadline(context: RunContext, deadline: float) -> float:
    value = context.metadata.get("_moduagent_execution_group_deadline")
    if not isinstance(value, str):
        return deadline
    absolute = datetime.fromisoformat(value).astimezone(timezone.utc)
    return _limit_deadline(deadline, absolute)


async def bind_delegation(
    context: RunContext,
    tools: tuple[DelegatedAgentTool, ...],
    *,
    absolute_deadline: datetime,
) -> None:
    """Bind the shared ledger and typed parent Tool context for this run."""

    incoming = context.request.delegation_context
    if incoming is not None:
        projection = incoming.to_dict()
        lineage = projection.get("lineage", {})
        if not isinstance(lineage, Mapping):
            raise ConfigurationError("delegation lineage projection is invalid")
        context.metadata["_moduagent_run_lineage"] = dict(lineage)
        context.metadata["_moduagent_execution_group_id"] = str(
            getattr(incoming, "execution_group_id")
        )
    if not tools:
        return

    from moduagent.delegation import (
        PARENT_DELEGATION_CONTEXT_KEY,
        ParentDelegationContext,
        RunLineage,
    )

    coordinators = tuple(tool.coordinator for tool in tools)
    coordinator = coordinators[0]
    if any(item is not coordinator for item in coordinators[1:]):
        raise ConfigurationError(
            "all DelegatedAgentTools on one Agent must share a coordinator"
        )
    ledger = coordinator.budget_ledger
    if context.budget_ledger is not None and context.budget_ledger is not ledger:
        raise ConfigurationError(
            "delegated child budget ledger does not match its Tool coordinator"
        )
    context.budget_ledger = ledger
    callers = {tool.caller for tool in tools}
    if len(callers) != 1:
        raise ConfigurationError(
            "all DelegatedAgentTools on one Agent must share a caller AgentRef"
        )
    caller = next(iter(callers))
    tenant = context.metadata.get("_moduagent_tenant")
    principal = context.metadata.get("_moduagent_principal")
    if not isinstance(tenant, str) or not isinstance(principal, str):
        raise ConfigurationError(
            "delegation requires trusted tenant and principal context"
        )
    existing_group_id = context.metadata.get("_moduagent_execution_group_id")
    existing_state = None
    if context.request.resume_run_id and isinstance(
        existing_group_id,
        str,
    ):
        load_group = getattr(ledger, "load_group", None)
        if not callable(load_group):
            raise ConfigurationError(
                "resumed delegation requires a loadable budget ledger"
            )
        existing_state = await load_group(existing_group_id)
        if existing_state is None:
            raise ConfigurationError(
                "resumed execution-group budget state is unavailable"
            )
    if existing_state is not None:
        if existing_state.limits != coordinator.limits:
            raise ConfigurationError("resumed execution-group limits do not match")
        raw_lineage = context.metadata.get("_moduagent_run_lineage", {})
        try:
            lineage = RunLineage.from_dict(raw_lineage)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                "resumed execution-group lineage is invalid"
            ) from exc
        parent = ParentDelegationContext(
            lineage=lineage,
            execution_group_id=existing_state.execution_group_id,
            principal=principal,
            tenant=tenant,
            parent_session_id=context.request.session_id,
            absolute_deadline=existing_state.absolute_deadline,
            limits=existing_state.limits,
            current_run_id=context.run_id,
        )
    else:
        parent = coordinator.parent_context(
            caller=caller,
            run_id=context.run_id,
            session_id=context.request.session_id,
            principal=principal,
            tenant=tenant,
            incoming=incoming,
            execution_group_id=None,
            absolute_deadline=(None if incoming is not None else absolute_deadline),
        )
    await ledger.ensure_group(
        parent.execution_group_id,
        parent.limits,
        absolute_deadline=parent.absolute_deadline,
    )
    context.metadata[PARENT_DELEGATION_CONTEXT_KEY] = parent
    context.metadata["_moduagent_run_lineage"] = parent.lineage.to_dict()
    context.metadata["_moduagent_execution_group_id"] = parent.execution_group_id
    context.metadata["_moduagent_execution_group_deadline"] = (
        parent.absolute_deadline.isoformat()
    )


async def validate_delegated_resume(
    request: RunRequest,
    snapshot: RunSnapshot,
) -> None:
    """Keep child checkpoints behind the receipt-owned private boundary."""

    lineage = snapshot.run_lineage
    depth = lineage.get("depth", 0)
    delegated = (
        type(depth) is int
        and depth > 0
        or snapshot.delegation_id is not None
        or snapshot.parent_tool_call_id is not None
        or snapshot.budget_lease_id is not None
    )
    incoming = request.delegation_context
    if delegated and incoming is None:
        raise StateMigrationError(
            "delegated checkpoint requires coordinator-owned resume context"
        )
    if not delegated:
        if incoming is not None:
            raise StateMigrationError(
                "root checkpoint cannot resume as a delegated child"
            )
        return
    projection = incoming.to_dict()
    incoming_lineage = projection.get("lineage")
    if not isinstance(incoming_lineage, Mapping) or dict(incoming_lineage) != dict(
        lineage
    ):
        raise StateMigrationError("delegated checkpoint lineage does not match")
    if projection.get("execution_group_id") != snapshot.execution_group_id:
        raise StateMigrationError("delegated checkpoint execution group does not match")
    if lineage.get("delegation_id") != snapshot.delegation_id or (
        lineage.get("parent_tool_call_id") != snapshot.parent_tool_call_id
    ):
        raise StateMigrationError(
            "delegated checkpoint receipt identity is inconsistent"
        )
    lease = request.budget_lease
    ledger = request.budget_ledger
    if lease is None or ledger is None:
        raise StateMigrationError("delegated checkpoint requires a budget lease")
    if getattr(lease, "execution_group_id", None) != snapshot.execution_group_id:
        raise StateMigrationError("delegated budget lease group does not match")
    if (
        snapshot.common_state.status
        not in {RunStatus.FAILED.value, RunStatus.CANCELLED.value}
        and getattr(lease, "lease_id", None) != snapshot.budget_lease_id
    ):
        raise StateMigrationError("delegated budget lease identity does not match")
    load_group = getattr(ledger, "load_group", None)
    if not callable(load_group):
        raise StateMigrationError("delegated budget ledger is not loadable")
    state = await load_group(str(snapshot.execution_group_id))
    if state is None:
        raise StateMigrationError("delegated execution-group state is unavailable")
    record = getattr(state, "leases", {}).get(getattr(lease, "lease_id", None))
    if record is None or getattr(record, "status", None) != "active":
        raise StateMigrationError("delegated budget lease is not active")
