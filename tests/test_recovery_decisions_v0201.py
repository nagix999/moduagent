import asyncio
from contextlib import closing
from dataclasses import replace

import pytest

import moduagent as m
from moduagent.testing import ScriptedModel, ScriptedTool
from test_recovery_consistency_v0171 import order_plan


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_ambiguous_plan_without_historical_counters(status):
    async def scenario():
        store = m.InMemoryCheckpointStore()
        model = ScriptedModel(order_plan(), m.ToolCall("a", "save"))
        save = ScriptedTool("save", TimeoutError(), side_effect_level="write")
        agent = m.Agent.create(
            model=model,
            instructions="Save.",
            tools=[save],
            execution="plan",
            checkpoint_store=store,
        )
        result = await agent.run("Q", session_id="s")
        snap = await store.load_snapshot(result.run_id)
        policy = dict(snap.common_state.compatibility_policy_state)
        policy.pop("_moduagent_tool_counts")
        legacy = replace(
            snap,
            common_state=replace(
                snap.common_state,
                status=status,
                resume_safety="resumable",
                compatibility_policy_state=policy,
            ),
        )
        await store.save_snapshot(legacy)
        view = await agent.get_run_status(result.run_id, session_id="s")
        assert view.requires_reconciliation and not view.can_resume
        assert view.reconciliation_keys == result.reconciliation_keys
        blocked = await agent.resume(result.run_id, session_id="s")
        assert blocked.error_summary["code"] == "checkpoint_resume_blocked"
        assert await store.load_snapshot(result.run_id) == legacy
        assert save.calls == 1 and model.calls == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("prior", ["write", "read"])
@pytest.mark.parametrize("decision", ["reject", "expire", "invalidate"])
def test_terminal_review_preserves_earlier_effects(prior, decision, monkeypatch):
    async def scenario(db):
        seen = []

        @m.tool(side_effect_level=prior, idempotent=prior == "read")
        async def first(context: m.ToolExecutionContext):
            """Run a first operation."""
            seen.append(context.idempotency_key)
            return "ok"

        second = ScriptedTool("second", "ok", side_effect_level="write")
        model = ScriptedModel(m.ToolCall("a", "first"), m.ToolCall("b", "second"))
        agent = m.Agent.create(
            instructions="Perform both operations.",
            model=model,
            tools=[first, second],
            checkpoint_store=m.InMemoryCheckpointStore(),
            execution_policy=m.ExecutionPolicy(
                "review", "1", approval=m.ApprovalPolicy(db)
            ),
        )
        initial = await agent.run("Q", session_id="s")
        await db.decide(initial.approval_id, approved=True, reviewer="test")
        paused = await agent.resume(initial.run_id, session_id="s")
        key = paused.approval_id
        if decision == "reject":
            await db.decide(key, approved=False, reviewer="test")
        elif decision == "expire":
            ticket = await db.get(key)
            expires = ticket.expires_at
            monkeypatch.setattr("moduagent.approvals.time.time", lambda: expires)
        else:
            await db.invalidate(key)
        before = await agent.get_run_status(initial.run_id, session_id="s")
        result = await agent.resume(initial.run_id, session_id="s")
        after = await agent.get_run_status(initial.run_id, session_id="s")
        for item in (before, result, after):
            if prior == "write":
                assert item.recovery_action == "RECONCILE"
                assert item.reconciliation_keys == tuple(seen)
            else:
                assert item.recovery_action == "STOP" and not item.reconciliation_keys
        assert not before.can_resume and not after.can_resume
        assert result.run_usage["tool_rejected"] == 1
        assert second.calls == 0 and len(seen) == 1
        model.assert_exhausted()

    with closing(m.InMemoryApprovalStore()) as db:
        asyncio.run(scenario(db))


@pytest.mark.parametrize("case", ["invalid", "denied"])
@pytest.mark.parametrize("prior", ["none", "previous", "same_batch"])
def test_unstarted_write_cannot_create_or_erase_effects(case, prior):
    async def scenario():
        keys = []

        @m.tool(side_effect_level="write")
        async def record(context: m.ToolExecutionContext):
            """Record an earlier effect."""
            keys.append(context.idempotency_key)
            return "ok"

        @m.tool(side_effect_level="write")
        async def save(count: int):
            """Save the count."""
            raise AssertionError("not eligible")

        class Authorizer:
            def authorize(self, tool, arguments, context):
                return case != "denied" or tool.name != "save"

        call = m.ToolCall("b", "save", {"count": "bad" if case == "invalid" else 1})
        first = m.ToolCall("a", "record")
        steps = [call]
        if prior == "previous":
            steps.insert(0, first)
        if prior == "same_batch":
            steps = [m.ModelResponse(m.Message.assistant(None, (first, call)))]
        agent = m.Agent.create(
            model=ScriptedModel(*steps, "done"),
            instructions="Save.",
            tools=[record, save],
            tool_authorizer=Authorizer(),
            requirements=[m.ToolCalledExactlyOnce("save")],
            checkpoint_store=m.InMemoryCheckpointStore(),
        )
        result = await agent.run("Q", session_id="s")
        view = await agent.get_run_status(result.run_id, session_id="s")
        assert result.run_usage["tool_invocations"] == len(keys) == int(prior != "none")
        assert result.run_usage["tool_rejected"] == 1
        assert result.error_summary["code"] == "tool_requirement_failed"
        for item in (result, view):
            assert item.recovery_action == ("RECONCILE" if keys else "STOP")
            assert item.reconciliation_keys == tuple(keys)

    asyncio.run(scenario())
