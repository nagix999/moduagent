import asyncio
from contextlib import closing

import pytest
from pydantic import BaseModel, Field

import moduagent as m
from test_execution_policy_v090 import Model
from test_tool_approval_v0100 import Scenario


@pytest.mark.parametrize(
    "case", ["default", "blocked", "invalid", "turns", "steps", "revoked", "changed"]
)
def test_prepare_effective_inputs_and_recheck(case):
    async def scenario():
        team = ["A"]
        seen, writes = [], []

        class Args(BaseModel):
            count: int
            group: str = Field(default_factory=lambda: team[0])

        @m.tool(input_model=Args, side_effect_level="write")
        async def record(count: int, group: str):
            """Record one entry."""
            writes.append((count, group))
            return "saved"

        def before(calls, ctx):
            seen.append(dict(calls[0].arguments))
            return case != "blocked" and not (case == "revoked" and len(seen) > 1)

        limits = m.RunLimits(
            max_model_turns=1 if case == "turns" else 5,
            max_steps=1 if case == "steps" else 5,
        )
        call = m.ToolCall("c", "record", {"count": "bad" if case == "invalid" else "2"})
        with closing(m.InMemoryApprovalStore()) as store:
            agent = m.Agent.create(
                model=Model(call, "done"),
                instructions="Record.",
                tools=[record],
                limits=limits,
                checkpoint_store=m.InMemoryCheckpointStore(),
                execution_policy=m.ExecutionPolicy(
                    "check", "1", before_tools=before, approval=m.ApprovalPolicy(store)
                ),
            )
            first = await agent.run("Q", session_id="s")
            if case in ("invalid", "blocked", "turns", "steps"):
                assert first.approval_id is None and first.error_summary
                assert first.run_usage["tool_calls"] == 0 and not writes
                return
            request = await store.get(first.approval_id)
            assert seen == [{"count": 2, "group": "A"}]
            assert request.calls[0].arguments == seen[0]
            team[0] = "B"
            if case == "changed":
                original = record.validate_arguments
                record.validate_arguments = lambda data: {
                    **original(data),
                    "group": "B",
                }
            await store.decide(first.approval_id, approved=True, reviewer="alice")
            result = await agent.resume(first.run_id, session_id="s")
            if case in ("revoked", "changed"):
                assert result.error_summary and not writes
            else:
                assert result.unwrap() == "done"
                assert writes == [(2, "A")] and len(seen) == 2

    asyncio.run(scenario())


def test_query_uncertain_write_without_retrying():
    async def scenario():
        log = []

        @m.tool(side_effect_level="write")
        async def write(context: m.ToolExecutionContext):
            """Simulate a completed remote write."""
            log.append(context.idempotency_key)
            return "ok"

        agent = m.Agent.create(
            model=Model(m.ToolCall("c", "write", {})), instructions="Go.", tools=[write]
        )
        result = await agent.run("Q")
        assert result.recovery_action == "RECONCILE"
        assert result.reconciliation_keys == tuple(log) and len(log) == 1

        async def lookup(key):
            return m.ToolOutcome.APPLIED if key in log else m.ToolOutcome.UNKNOWN

        checks = await m.check_tool_outcomes(result, lookup)
        assert checks == (m.OutcomeCheck(log[0], m.ToolOutcome.APPLIED),)
        assert len(log) == 1

    asyncio.run(scenario())


def test_authorizer_denial_prevents_a_review():
    async def scenario():
        s = Scenario()
        agent = s.build()

        class Deny:
            def authorize(self, tool, arguments, context):
                return False

        agent.runtime.tool_executor.authorizer = Deny()
        result = await agent.run("Q")
        assert result.error_summary["code"] == "approval_unauthorized"
        assert not result.approval_id and not s.writes
        s.reviews.close()

    asyncio.run(scenario())
