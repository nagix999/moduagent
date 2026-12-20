"""Run identity, delegated recovery and terminal error contracts."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from moduagent import (
    Agent,
    DelegationContext,
    FinishReason,
    InMemoryCheckpointStore,
    InMemoryDiagnosticSink,
    RunCheckpoint,
    RunContext,
    RunLimits,
    RunLineage,
    RunRequest,
    RuntimeBindings,
)
from moduagent.delegation import BudgetExceeded
from moduagent.errors import CheckpointNotFoundError, StateMigrationError
from moduagent.persistence.snapshot import identity_scope_digest
from moduagent.runtime._identity import AgentIdentity, resolve_claims


class UnusedModel:
    async def complete(self, request):
        raise AssertionError("setup failure must stop the run before model I/O")


def _child() -> DelegationContext:
    return DelegationContext(
        lineage=RunLineage(
            root_run_id="root",
            parent_run_id="root",
            delegation_id="delegation",
            parent_tool_call_id="call",
            caller_agent_id="parent",
            agent_id="child",
            agent_version="1.0.0",
            agent_path=("parent@1.0.0", "child@1.0.0"),
            depth=1,
        ),
        execution_group_id="group",
        tenant="trusted-tenant",
        principal="trusted-principal",
        absolute_deadline=datetime.now(timezone.utc) + timedelta(seconds=10),
        child_session_id="child-session",
    )


class StalledLedger:
    def __init__(self):
        self.reads = 0
        self.cancelled = False

    async def load_group(self, group_id):
        assert group_id == "group"
        self.reads += 1
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def reserve_model_turn(self, *args, **kwargs):
        raise AssertionError("no reservation before validation")

    async def reserve_tool_call(self, *args, **kwargs):
        raise AssertionError("no reservation before validation")


def _request(child, ledger):
    return RunRequest(
        "",
        child.child_session_id,
        user_context={"tenant": "other", "principal": "other"},
        resume_run_id="run",
        delegation_context=child,
        budget_ledger=ledger,
        budget_lease=SimpleNamespace(lease_id="lease", execution_group_id="group"),
    )


def test_delegated_claims_and_event_fields_are_separate() -> None:
    def unexpected_provider():
        pytest.fail("a delegated child must inherit both claims")

    request = _request(_child(), StalledLedger())
    bindings = RuntimeBindings(
        tenant_context_provider=unexpected_provider,
        principal_context_provider=unexpected_provider,
    )
    claims = asyncio.run(resolve_claims(request, bindings))
    assert claims["_moduagent_tenant"] == "trusted-tenant"
    assert claims["_moduagent_principal"] == "trusted-principal"

    context = RunContext(run_id="run", request=request, messages=[], metadata=claims)
    identity = AgentIdentity.from_config("child", None, None, None)
    fields = identity.attach(context)
    context.metadata["_moduagent_run_lineage"]["root_run_id"] = "changed"
    assert fields == {
        "execution_group_id": "group",
        "root_run_id": "root",
        "parent_run_id": "root",
        "delegation_id": "delegation",
        "agent_id": "child",
        "agent_version": None,
        "depth": 1,
    }
    with pytest.raises(TypeError):
        fields["depth"] = 9


@pytest.mark.parametrize("mismatch", [False, True])
def test_delegated_resume_validates_scope_before_timed_ledger_read(mismatch) -> None:
    async def scenario() -> None:
        child = _child()
        ledger = StalledLedger()
        store = InMemoryCheckpointStore()
        snapshot = RunCheckpoint(
            run_id="run",
            session_id=child.child_session_id,
            messages=(),
            run_lineage=child.lineage.to_dict(),
            execution_group_id=child.execution_group_id,
            delegation_id=child.lineage.delegation_id,
            parent_tool_call_id=child.lineage.parent_tool_call_id,
            budget_lease_id="lease",
            tenant_scope_digest=identity_scope_digest("tenant", child.tenant),
            principal_scope_digest=identity_scope_digest(
                "principal", "other" if mismatch else child.principal
            ),
        ).to_snapshot()
        await store.save_snapshot(snapshot)
        agent = Agent.create(
            name="child",
            model=UnusedModel(),
            instructions="test",
            limits=RunLimits(timeout_seconds=0.2),
            checkpoint_store=store,
        )
        result = await asyncio.wait_for(
            agent.runtime.execute(_request(child, ledger)), timeout=2
        )
        if mismatch:
            assert result.error_summary["category"] == "state_migration"
            assert ledger.reads == 0
        else:
            assert result.finish_reason is FinishReason.TIMEOUT
            assert result.error_summary["code"] == "run_timeout"
            assert ledger.reads == 1 and ledger.cancelled
        assert not result.error_summary["resumable"]
        assert await store.load_snapshot("run") == snapshot

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "error, code, operation, reason",
    [
        (
            CheckpointNotFoundError("private"),
            "checkpoint_not_found",
            "operation",
            "error",
        ),
        (
            StateMigrationError("private"),
            "checkpoint_migration_failed",
            "operation",
            "error",
        ),
        (asyncio.TimeoutError("private"), "run_timeout", "deadline", "timeout"),
        (
            BudgetExceeded("execution_group_tool_calls_exceeded"),
            "execution_group_tool_calls_exceeded",
            "execution_group_budget",
            "max_tool_calls",
        ),
    ],
)
def test_terminal_diagnostic_matches_result(error, code, operation, reason) -> None:
    def provider():
        raise error

    sink = InMemoryDiagnosticSink()
    agent = Agent.create(
        model=UnusedModel(),
        instructions="test",
        runtime_bindings=RuntimeBindings(tenant_context_provider=provider),
        diagnostic_sink=sink,
    )
    result = asyncio.run(agent.run("work", session_id="s"))
    assert result.finish_reason.value == reason
    (record,) = sink.for_run(result.run_id)
    summary = result.error_summary
    assert record.code == summary["code"] == code
    assert record.operation == summary["operation"] == operation
    assert record.category == summary["category"]
    assert record.failure_id == result.failure_id
    assert "private" not in repr((result.error, summary))
