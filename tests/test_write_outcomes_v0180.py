import asyncio
from contextlib import closing

import pytest

import moduagent as m
from moduagent.testing import ScriptedModel, ScriptedTool
from test_recovery_consistency_v0171 import order_plan


@pytest.mark.parametrize("engine", ["standard", "plan"])
@pytest.mark.parametrize("approval", [False, True])
def test_lost_reply_blocks_repeat_and_final_answer(engine, approval):
    async def scenario(store):
        log = []

        @m.tool(side_effect_level="write", timeout_seconds=0.05)
        async def save(context: m.ToolExecutionContext):
            """Save a change."""
            log.append(context.idempotency_key)
            await asyncio.Event().wait()

        model = ScriptedModel(
            *([order_plan()] if engine == "plan" else []),
            m.ToolCall("first", "save"),
            m.ToolCall("second", "save"),
            "done",
        )
        agent = m.Agent.create(
            instructions="Save once.",
            model=model,
            tools=[save],
            execution=engine,
            checkpoint_store=m.InMemoryCheckpointStore(),
            execution_policy=(
                m.ExecutionPolicy("review", "1", approval=m.ApprovalPolicy(store))
                if approval
                else None
            ),
        )
        result = await agent.run("go", session_id="s")
        if approval:
            assert result.approval_id and not log
            await store.decide(result.approval_id, approved=True, reviewer="test")
            result = await agent.resume(result.run_id, session_id="s")
        assert result.error_summary["code"] == "tool_outcome_unknown"
        assert result.recovery_action == "RECONCILE"
        assert len(log) == 1 and result.reconciliation_keys == tuple(log)
        view = await agent.get_run_status(result.run_id, session_id="s")
        assert view.requires_reconciliation and not view.can_resume
        assert view.reconciliation_keys == tuple(log)
        blocked = await agent.resume(result.run_id, session_id="s")
        assert blocked.error_summary["code"] == "checkpoint_resume_blocked"
        assert len(log) == 1 and model.calls == (2 if engine == "plan" else 1)

    with closing(m.InMemoryApprovalStore()) as store:
        asyncio.run(scenario(store))


@pytest.mark.parametrize("parallel", [True, False])
def test_only_started_writes_appear_in_a_partial_batch(parallel):
    async def scenario():
        log = []

        @m.tool(side_effect_level="write")
        async def save(context: m.ToolExecutionContext):
            """Record a change."""
            log.append(context.idempotency_key)
            if len(log) == 2:
                raise RuntimeError("private data")
            return "ok"

        calls = tuple(m.ToolCall(str(i), "save") for i in range(3))
        response = m.ModelResponse(m.Message.assistant(None, calls))
        agent = m.Agent.create(
            instructions="Save three orders.",
            tools=[save],
            model=ScriptedModel(response),
            limits=m.RunLimits(parallel_tool_calls=parallel),
        )
        result = await agent.run("go")
        assert result.recovery_action == "RECONCILE"
        assert len(log) == 2 and result.reconciliation_keys == tuple(log)
        usage = result.run_usage
        assert usage["tool_requests"] == 3
        assert usage["tool_invocations"] == 2
        assert usage["tool_successes"] == usage["tool_failures"] == 1
        assert usage["tool_rejected"] == 1
        assert "private data" not in str(result.error_summary)

        async def lookup(key):
            return m.ToolOutcome.APPLIED if key == log[0] else m.ToolOutcome.UNKNOWN

        checks = await m.check_tool_outcomes(result, lookup)
        assert [c.outcome for c in checks] == ["applied", "unknown"]
        assert len(log) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("legacy", [False, True])
def test_not_deduplicated_by_arguments(legacy):
    tool = ScriptedTool(
        "save",
        RuntimeError("handled") if legacy else "ok",
        "ok",
        side_effect_level="write",
        uncertain_outcome="continue" if legacy else None,
    )
    agent = m.Agent.create(
        instructions="Save.",
        model=ScriptedModel(m.ToolCall("A", "save"), m.ToolCall("B", "save"), "done"),
        tools=[tool],
    )
    assert asyncio.run(agent.run("go")).output == "done"
    tool.assert_exhausted()


def test_operation_key_uses_trusted_tenant_and_business_identity():
    def ctx(run, tenant):
        return m.ToolExecutionContext(
            run_id=run, trusted_identity=m.ToolExecutionIdentity(tenant, "user")
        )

    a = ctx("r1", "one")
    key = a.operation_key("order", "123")
    assert key == ctx("r2", "one").operation_key("order", "123")
    assert key != ctx("r1", "two").operation_key("order", "123")
    assert key != a.operation_key("cancel", "123")
    assert key != a.operation_key("order", "456")
    with pytest.raises(ValueError):
        a.operation_key("", "123")
    with pytest.raises(ValueError):
        ScriptedTool("read", side_effect_level="read", uncertain_outcome="continue")
    with pytest.raises(ValueError):
        ScriptedTool("save", side_effect_level="write", uncertain_outcome="ignore")


def test_public_failure_omits_keys_and_private_errors():
    async def scenario():
        agent = m.Agent.create(
            instructions="Save.",
            model=ScriptedModel(m.ToolCall("c", "save")),
            tools=[
                ScriptedTool("save", TimeoutError("secret"), side_effect_level="write")
            ],
            checkpoint_store=m.InMemoryCheckpointStore(),
        )
        events = [
            event
            async for event in agent.stream(
                "go", session_id="s", include_internal=False
            )
        ]
        result = events[-1].data["result"]
        view = await agent.get_run_status(result.run_id, session_id="s")
        assert result.recovery_action == "RECONCILE"
        assert not result.reconciliation_keys and len(view.reconciliation_keys) == 1
        assert view.reconciliation_keys[0] not in repr(events)
        assert "secret" not in repr(events)

    asyncio.run(scenario())


def test_approval_cannot_authorize_a_weaker_write_policy():
    async def scenario(store):
        checkpoints = m.InMemoryCheckpointStore()

        def agent(tool):
            return m.Agent.create(
                instructions="Save.",
                model=ScriptedModel(m.ToolCall("c", "save"), "done"),
                tools=[tool],
                checkpoint_store=checkpoints,
                execution_policy=m.ExecutionPolicy(
                    "review", "1", approval=m.ApprovalPolicy(store)
                ),
            )

        protected = ScriptedTool("save", "ok", side_effect_level="write")
        legacy = ScriptedTool(
            "save", "ok", side_effect_level="write", uncertain_outcome="continue"
        )
        with pytest.raises(AttributeError):
            protected.uncertain_outcome = "continue"
        first = await agent(protected).run("go", session_id="s")
        await store.decide(first.approval_id, approved=True, reviewer="test")
        result = await agent(legacy).resume(first.run_id, session_id="s")
        assert result.error_summary["code"] == "checkpoint_migration_failed"
        assert protected.calls == legacy.calls == 0

    with closing(m.InMemoryApprovalStore()) as store:
        asyncio.run(scenario(store))
