"""Pause before reserving a batch. Resume the reviewed calls without a model turn."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Iterable
from typing import Any

from moduagent.approvals import (
    ApprovalError,
    ApprovalPolicy,
    ApprovalRequest,
    TerminalApprovalError,
)
from moduagent.execution.base import (
    EngineContext,
    EngineEmission,
    EngineOutcome,
    ExecutionServices,
)
from moduagent.messages import FinishReason, MessageRole, ToolCall
from moduagent.resume_context import ResumeContext
from moduagent.tools import ToolExecutionContext, ToolSchema


_PENDING = "_moduagent_pending_approval"
_REFERENCE = "_moduagent_resume_context"


async def _capture_context(context: EngineContext) -> None:
    policy = context.result_contract.policy
    if policy is None or policy.resume_context is None:
        return
    run = context.run
    info = ResumeContext(
        run.run_id,
        run.request.session_id,
        run.policy_state.get(_REFERENCE),
        tuple(
            message
            for message in (
                *run.messages[run.current_run_start :],
                *run.internal_messages,
            )
            if message.role is MessageRole.TOOL
        ),
    )
    try:
        run.policy_state[_REFERENCE] = await policy.resume_context.reference(info)
    except Exception:
        raise ApprovalError("approval_context_capture_failed") from None


async def _restore_context(context: EngineContext) -> None:
    run = context.run
    policy = context.result_contract.policy
    if policy is None or policy.resume_context is None:
        if _REFERENCE in run.policy_state:
            raise ApprovalError("approval_context_unavailable")
        return
    ref = run.policy_state.get(_REFERENCE)
    info = ResumeContext(run.run_id, run.request.session_id, ref)
    try:
        run.restored_context = await policy.resume_context.resolve(ref, info)
    except Exception:
        raise ApprovalError("approval_context_unavailable") from None


def _policy(context: EngineContext) -> ApprovalPolicy | None:
    policy = context.result_contract.policy
    return policy.approval if policy else None


def _binding(
    context: EngineContext,
    approval_id: str,
    calls: tuple[ToolCall, ...],
    expires_at: float,
) -> str:
    run = context.run
    ref = run.policy_state.get(_REFERENCE)
    try:
        data = json.dumps(
            [
                approval_id,
                run.run_id,
                run.request.session_id,
                dict(run.request.user_context),
                run.step,
                expires_at,
                [call.to_dict() for call in calls],
                *([ref] if ref is not None else []),
            ],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (ValueError, TypeError):
        raise ApprovalError("approval_invalid_input") from None
    return hashlib.sha256(data.encode()).hexdigest()


def paused(context: EngineContext) -> EngineEmission:
    ticket = context.run.policy_state[_PENDING]
    return EngineEmission(
        outcome=EngineOutcome(
            FinishReason.WAITING_FOR_APPROVAL,
            metadata={"approval_id": ticket["id"]},
        )
    )


def tool_batch_cost(
    context: EngineContext,
    calls: tuple[ToolCall, ...],
    schemas: Iterable[ToolSchema],
    *,
    used: int,
    limit: int,
) -> int | None:
    """Count fresh requests once. Only charge after admission and approval."""
    run = context.run
    if _PENDING not in run.policy_state:
        run.count_tools("tool_requests", len(calls))
    exempt = {schema.name for schema in schemas if not schema.counts_toward_tool_limit}
    cost = sum(call.name not in exempt for call in calls)
    if used + cost > limit:
        run.count_tools("tool_rejected", len(calls))
        return None
    return cost


async def request_approval(
    context: EngineContext,
    calls: tuple[ToolCall, ...],
    services: ExecutionServices,
    *,
    turns: int,
    last_step: bool = False,
) -> bool:
    policy = _policy(context)
    run = context.run
    review = bool(policy and policy.required(calls))
    prepare = getattr(services, "preflight_tools", None)
    if not review or policy is None:
        if prepare is not None and (
            last_step
            or run.metadata.get("_moduagent_model_turns", 0) + turns
            > context.config.limits.max_model_turns
        ):
            try:
                await prepare(
                    context, calls, review=False, turns=turns, last_step=last_step
                )
            except ApprovalError:
                run.count_tools("tool_rejected", len(calls))
                raise
        return False
    if _PENDING in run.policy_state:
        return False
    if prepare is None:
        raise ApprovalError("approval_unsupported_executor")
    if run.request.delegation_context is not None:
        raise ApprovalError("approval_delegation_unsupported")
    if not calls or len({c.id for c in calls}) != len(calls):
        raise ApprovalError("approval_invalid_input")
    try:
        calls = await prepare(
            context, calls, review=True, turns=turns, last_step=last_step
        )
    except Exception:
        run.count_tools("tool_rejected", len(calls))
        raise
    await _capture_context(context)
    approval_id = uuid.uuid4().hex
    expires = time.time() + policy.ttl_seconds
    binding = _binding(context, approval_id, calls, expires)
    staged = callable(getattr(policy.store, "activate", None))
    request = ApprovalRequest(
        approval_id,
        run.run_id,
        run.request.session_id,
        expires,
        calls,
        status="preparing" if staged else "pending",
    )
    try:
        await policy.store.submit(request)
    except Exception:
        raise ApprovalError("approval_store_failed") from None
    run.new_approval_id = approval_id
    run.policy_state[_PENDING] = {
        "id": approval_id,
        "binding": binding,
        "expires": expires,
    }
    run.metadata["_moduagent_resume_safety"] = "resumable"
    return True


def _verify(
    context: EngineContext, ticket: dict[str, Any], calls: tuple[ToolCall, ...]
) -> None:
    if ticket["binding"] != _binding(context, ticket["id"], calls, ticket["expires"]):
        raise ApprovalError("approval_mismatch")


def _check_expiry(ticket: dict[str, Any]) -> None:
    if time.time() >= ticket["expires"]:
        raise TerminalApprovalError("approval_expired")


async def _verified_request(
    context: EngineContext, ticket: dict[str, Any]
) -> ApprovalRequest:
    run = context.run
    policy = _policy(context)
    if policy is None:
        raise ApprovalError("approval_mismatch")
    try:
        request = await policy.store.get(ticket["id"])
    except Exception:
        raise ApprovalError("approval_store_failed") from None
    if (
        not isinstance(request, ApprovalRequest)
        or request.run_id != run.run_id
        or request.session_id != run.request.session_id
        or request.approval_id != ticket["id"]
        or request.expires_at != ticket["expires"]
        or not request.calls
    ):
        raise ApprovalError("approval_mismatch")
    _verify(context, ticket, request.calls)
    return request


def _record_claim_keys(context: EngineContext, request: ApprovalRequest) -> None:
    run = context.run
    pending = ToolExecutionContext(
        run_id=run.run_id,
        _batch_index=run.policy_state.get("_moduagent_tool_batch", 0) + 1,
    )
    run.policy_state.setdefault("_moduagent_outcome_keys", []).extend(
        pending.for_call(call.id).idempotency_key for call in request.calls
    )


async def inspect_approval(context: EngineContext) -> tuple[str | None, str | None]:
    """Read an already verified checkpoint without restoring application data."""
    ticket = context.run.policy_state.get(_PENDING)
    if ticket is None:
        return None, None
    request = await _verified_request(context, ticket)
    if request.status == "consumed":
        _record_claim_keys(context, request)
    return request.approval_id, request.status


async def activate_approval(context: EngineContext) -> None:
    policy = _policy(context)
    ticket = context.run.policy_state.get(_PENDING)
    if policy is None or ticket is None:
        raise ApprovalError("approval_missing")
    activate = getattr(policy.store, "activate", None)
    if callable(activate):
        try:
            await activate(ticket["id"])
        except Exception:
            raise ApprovalError("approval_activation_failed") from None


async def reviewed_calls(context: EngineContext) -> tuple[ToolCall, ...] | None:
    """None starts a normal turn. An empty tuple means a still-pending review."""
    run = context.run
    ticket = run.policy_state.get(_PENDING)
    if ticket is None:
        if run.request.resume_run_id and _REFERENCE in run.policy_state:
            await _restore_context(context)
        return None
    request = await _verified_request(context, ticket)
    if request.status in {"invalidated", "rejected", "expired"}:
        run.count_tools("tool_rejected", len(request.calls))
    if request.status == "preparing":
        _check_expiry(ticket)
        await activate_approval(context)
        return ()
    if request.status == "invalidated":
        raise TerminalApprovalError("approval_invalidated")
    if request.status not in ("pending", "approved", "rejected", "expired"):
        if request.status == "consumed":
            _record_claim_keys(context, request)
        raise ApprovalError("approval_conflict")
    _check_expiry(ticket)
    if request.status == "expired":
        raise TerminalApprovalError("approval_expired")
    if request.status == "pending":
        return ()
    if request.status == "rejected":
        raise TerminalApprovalError("approval_rejected")
    await _restore_context(context)
    return request.calls


async def consume_approval(context: EngineContext, calls: tuple[ToolCall, ...]) -> None:
    policy = _policy(context)
    if not policy:
        return
    run = context.run
    ticket = run.policy_state.get(_PENDING)
    if ticket is None:
        if policy.required(calls):
            raise ApprovalError("approval_missing")
        return
    _verify(context, ticket, calls)
    _check_expiry(ticket)
    # A crash following the claim cannot be interpreted as permission to retry.
    run.metadata["_moduagent_resume_safety"] = "manual_required"
    try:
        if await policy.store.consume(ticket["id"]) is not None:
            raise ApprovalError("approval_conflict")
    except Exception:
        raise ApprovalError("approval_conflict") from None
    del run.policy_state[_PENDING]
