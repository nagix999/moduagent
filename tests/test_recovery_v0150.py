import asyncio
from contextlib import closing

import pytest

import moduagent as m
from moduagent.errors import StateMigrationError
from moduagent.testing import ScriptedModel, ScriptedTool
from test_tool_approval_v0100 import Scenario


@pytest.mark.parametrize("mode", ["standard", "plan"])
def test_get_run_status_is_read_only_and_scoped(mode):
    async def scenario():
        s = Scenario(mode)
        with closing(s.reviews):
            agent = s.build()
            first = await agent.run("Q", session_id="s")
            before = await s.checkpoints.load_snapshot(first.run_id)
            turns = len(s.model.requests)
            with pytest.raises(StateMigrationError):
                await agent.get_run_status(first.run_id, session_id="other")
            with pytest.raises(StateMigrationError):
                await s.build(version="2").get_run_status(first.run_id, session_id="s")
            pending = await agent.get_run_status(first.run_id, session_id="s")
            assert pending.approval_id == first.approval_id
            assert pending.recovery_action == "AWAIT_APPROVAL"
            assert pending.model_turns == turns and not pending.can_resume
            assert "private-argument" not in repr(pending)
            await s.reviews.decide(first.approval_id, approved=True, reviewer="alice")
            ready = await agent.get_run_status(first.run_id, session_id="s")
            assert ready.can_resume and ready.approval_status == "approved"
            assert not s.writes and len(s.model.requests) == turns
            assert before == await s.checkpoints.load_snapshot(first.run_id)
            result = await agent.resume(first.run_id, session_id="s")
            assert result.run_usage["tool_invocations"] == 1
            assert result.run_usage["tool_requests"] == 1
            assert result.run_usage["tool_successes"] == 1
            assert m.BatchUsage.from_results([result]).tool_invocations == 1

    asyncio.run(scenario())


def test_status_after_cancel_recovers_keys_without_replaying():
    async def scenario():
        rows = []
        called = asyncio.Event()
        store = m.InMemoryCheckpointStore()

        @m.tool(side_effect_level="write")
        async def save(context: m.ToolExecutionContext):
            """Simulate a recorded operation awaiting a reply."""
            rows.append((context.run_id, context.idempotency_key))
            called.set()
            await asyncio.Event().wait()

        model = ScriptedModel(m.ToolCall("c", "save", {}))
        agent = m.Agent.create(
            model=model, instructions="Save.", tools=[save], checkpoint_store=store
        )
        task = asyncio.create_task(agent.run("Q", session_id="s"))
        try:
            await asyncio.wait_for(called.wait(), 2)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        run_id, key = rows[0]
        status = await agent.get_run_status(run_id, session_id="s")
        assert not status.can_resume and status.requires_reconciliation
        assert status.reconciliation_keys == (key,) and key not in repr(status)

        async def lookup(candidate):
            assert candidate == key
            return m.ToolOutcome.APPLIED

        assert (await status.check_tool_outcomes(lookup))[0].outcome == "applied"
        assert len(rows) == model.calls == 1

    asyncio.run(scenario())


def test_repair_prepared_pause_after_activation_outage():
    class FailOnce(m.InMemoryApprovalStore):
        failed = False

        async def activate(self, key):
            if not self.failed:
                self.failed = True
                raise RuntimeError("outage")
            await super().activate(key)

    async def scenario():
        s = Scenario()
        with closing(s.reviews), closing(FailOnce()) as store:
            agent = s.build(store=store)
            r = await agent.run("Q", session_id="s")
            assert r.error_summary["code"] == "approval_activation_failed"
            view = await agent.get_run_status(r.run_id, session_id="s")
            assert view.can_resume and view.approval_status == "preparing"
            with pytest.raises(m.ApprovalError):
                await store.decide(view.approval_id, approved=True, reviewer="alice")
            pause = await agent.resume(r.run_id, session_id="s")
            assert pause.approval_id == view.approval_id
            await store.decide(view.approval_id, approved=True, reviewer="alice")
            assert (await agent.resume(r.run_id, session_id="s")).unwrap() == "ok"
            assert len(s.model.requests) == 2 and len(s.writes) == 1

    asyncio.run(scenario())


def test_revocation_is_not_an_invocation():
    async def scenario():
        allowed = True
        tool = ScriptedTool("save", "ok", side_effect_level="write")
        with closing(m.InMemoryApprovalStore()) as store:
            policy = m.ExecutionPolicy(
                "review",
                "1",
                before_tools=lambda calls, info: allowed,
                approval=m.ApprovalPolicy(store),
            )
            agent = m.Agent.create(
                model=ScriptedModel(m.ToolCall("a", "save", {})),
                instructions="Save.",
                tools=[tool],
                checkpoint_store=m.InMemoryCheckpointStore(),
                execution_policy=policy,
            )
            r = await agent.run("Q", session_id="s")
            await store.decide(r.approval_id, approved=True, reviewer="alice")
            allowed = False
            denied = await agent.resume(r.run_id, session_id="s")
            assert denied.run_usage["tool_invocations"] == tool.calls == 0
            assert denied.run_usage["tool_rejected"] == 1
            assert (await store.get(r.approval_id)).status == "invalidated"

    asyncio.run(scenario())
