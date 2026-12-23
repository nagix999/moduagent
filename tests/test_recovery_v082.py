"""Regression coverage for actions callers can actually perform."""

import asyncio

import pytest
from pydantic import BaseModel

from moduagent import (
    Agent,
    AgentConfig,
    DecisionKind,
    ExecutionDecision,
    InMemoryCheckpointStore,
    RedisCheckpointStore,
    RunLimits,
    StandardDecisionPolicy,
    ToolCall,
    tool,
)
from test_runtime_safety_v064 import Model


@pytest.mark.parametrize("staged", [False, True])
def test_invalid_last_response_cannot_consume_another_turn(staged):
    class Count(BaseModel):
        count: int

    async def scenario():
        model = Model("draft", "invalid") if staged else Model("invalid")
        turns = 2 if staged else 1
        agent = Agent.create(
            instructions="Report.",
            model=model,
            output=Count,
            limits=RunLimits(max_model_turns=turns),
            finalization_mode="always" if staged else "structured_only",
            checkpoint_store=InMemoryCheckpointStore(),
        )
        result = await agent.run("Q", session_id="s")
        assert result.error_summary["code"] == "output_validation_failed"
        assert result.recovery_action == "STOP"
        again = await agent.resume(result.run_id, session_id="s")
        assert not again.error_summary["resumable"]
        assert model.calls == turns

    asyncio.run(scenario())


def test_terminal_policy_does_not_offer_a_resume_loop():
    class Reject(StandardDecisionPolicy):
        async def decide(self, context, response):
            return ExecutionDecision(DecisionKind.FAIL, error_message="rejected")

    agent = Agent(
        config=AgentConfig("test", "Answer."),
        model=Model("draft"),
        decision_policy=Reject(),
        checkpoint_store=InMemoryCheckpointStore(),
    )
    assert asyncio.run(agent.run("Q")).recovery_action == "STOP"


@pytest.mark.parametrize("level, action", [("read", "RETRY"), ("write", "RECONCILE")])
def test_transient_error_with_ephemeral_tool_results(level, action):
    @tool(idempotent=True, side_effect_level=level)
    async def lookup() -> str:
        """Look up an item."""
        return "ok"

    agent = Agent.create(
        model=Model(ToolCall("1", "lookup", {}), ConnectionError()),
        instructions="Report.",
        tools=[lookup],
        checkpoint_store=InMemoryCheckpointStore(),
    )
    result = asyncio.run(agent.run("Q"))
    assert result.error_summary["code"] == "model_connection_error"
    assert result.recovery_action == action
    assert result.error_summary["retryable"] is (action == "RETRY")


def test_session_protection_needs_run_ownership():
    with pytest.raises(ValueError, match="lease_ttl"):
        RedisCheckpointStore(object(), serialize_sessions=True)
    with pytest.raises(TypeError, match="bool"):
        RedisCheckpointStore(object(), serialize_sessions=1)
