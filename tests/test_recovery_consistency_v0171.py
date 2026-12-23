import asyncio
import json
from dataclasses import replace

import pytest

import moduagent as m
from moduagent.testing import RunReport, ScriptedModel, ScriptedTool, verify_store
from test_execution_policy_v090 import plan


def order_plan():
    data = json.loads(plan("step"))
    data["steps"][0]["allowed_tools"] = ["save"]
    return json.dumps(data)


def test_failed_revision_never_saves_the_old_step_as_resumable():
    async def scenario():
        store = m.InMemoryCheckpointStore()
        model = ScriptedModel(
            order_plan(), m.ToolCall("1", "save"), RuntimeError("offline")
        )
        # Exercise revision after an explicitly recoverable tool failure.
        tool = ScriptedTool(
            "save",
            TimeoutError(),
            side_effect_level="write",
            uncertain_outcome="continue",
        )
        agent = m.Agent.create(
            execution="plan",
            model=model,
            instructions="Save.",
            tools=[tool],
            checkpoint_store=store,
        )
        result = await agent.run("Q", session_id="s")
        snapshot = await store.load_snapshot(result.run_id)
        assert snapshot.engine.state["phase"] == "failed"
        assert result.recovery_action == "RECONCILE"
        view = await agent.get_run_status(result.run_id, session_id="s")
        assert not view.can_resume and view.requires_reconciliation
        assert len(view.reconciliation_keys) == 1
        blocked = await agent.resume(result.run_id, session_id="s")
        assert blocked.error_summary["code"] == "checkpoint_resume_blocked"
        # Read an old ambiguous snapshot without rewriting it.
        legacy = replace(
            snapshot,
            common_state=replace(snapshot.common_state, resume_safety="resumable"),
            engine=replace(
                snapshot.engine,
                state={**snapshot.engine.state, "phase": "step_result"},
            ),
        )
        await store.save_snapshot(legacy)
        view = await agent.get_run_status(result.run_id, session_id="s")
        assert view.requires_reconciliation
        blocked = await agent.resume(result.run_id, session_id="s")
        assert blocked.error_summary["code"] == "checkpoint_resume_blocked"
        assert await store.load_snapshot(result.run_id) == legacy
        assert tool.calls == 1
        model.assert_exhausted()

    asyncio.run(scenario())


@pytest.mark.parametrize("action", ["stop", "review"])
def test_lookup_preserves_manual_review(action):
    async def scenario():
        verdict = m.ValidationResult(False, "rule", action)
        agent = m.Agent.create(
            model=ScriptedModel("draft"),
            instructions="Check.",
            validators=[m.ResultValidator("gate", "1", lambda v, ctx: verdict)],
            checkpoint_store=m.InMemoryCheckpointStore(),
        )
        result = await agent.run("Q", session_id="s")
        view = await agent.get_run_status(result.run_id, session_id="s")
        assert view.recovery_action == result.recovery_action
        assert not view.can_resume and "draft" not in repr(view)

    asyncio.run(scenario())


@pytest.mark.parametrize("engine", ["standard", "plan"])
def test_budget_rejections_count_requests_without_spending_quota(engine):
    calls = (m.ToolCall("1", "save"), m.ToolCall("2", "save"))
    batch = m.ModelResponse(m.Message.assistant(None, calls))
    turns = [order_plan(), batch] if engine == "plan" else [batch]
    agent = m.Agent.create(
        model=ScriptedModel(*turns),
        instructions="Save.",
        execution=engine,
        tools=[ScriptedTool("save", side_effect_level="write")],
        limits=m.RunLimits(max_tool_calls=1),
    )
    result = asyncio.run(agent.run("go"))
    counts = m.BatchUsage.from_results([result])
    assert counts.tool_requests == counts.tool_rejected == 2
    assert counts.tool_invocations == counts.tool_calls == 0


@pytest.mark.parametrize("stream", [False, True])
def test_report_compares_outcomes_without_tool_trace(stream):
    async def report(response):
        agent = m.Agent.create(
            model=ScriptedModel(m.ToolCall("1", "save"), "done"),
            tools=[ScriptedTool("save", response)],
            instructions="Save.",
            tool_trace_mode="summary" if stream else "off",
        )
        if stream:
            events = [e async for e in agent.stream("go", include_internal=False)]
            result = events[-1].data["result"]
        else:
            result = await agent.run("go")
        assert not result.tool_trace
        return RunReport.from_result(result)

    before = asyncio.run(report("ok"))
    after = asyncio.run(report(ValueError("failed")))
    assert after.compare(before).requires_review
    assert RunReport.from_json(after.to_json()) == after
    old = json.loads(after.to_json())
    old.pop("tool_failures")
    assert RunReport.from_json(json.dumps(old)).tool_failures is None


def test_implicit_append_once_is_exercised():
    class Broken(m.InMemoryConversationStore):
        async def append_once(self, key, token, messages):
            await self.append(key, messages)
            return True

    store = Broken()
    del store.supports_idempotent_append
    result = asyncio.run(verify_store(store, kind="conversation", exercise=True))
    assert result.failed == ("round_trip",)
