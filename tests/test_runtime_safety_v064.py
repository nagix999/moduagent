"""Regression tests use real runs, with no network or remote side effects."""

import asyncio

import pytest

from moduagent import (
    Agent,
    AgentRunError,
    InMemoryCheckpointStore,
    InMemoryConversationStore,
    Message,
    ModelCapabilities,
    ModelResponse,
    RunLimits,
    ToolCall,
    tool,
)
from moduagent.errors import ConfigurationError


class Model:
    capabilities = ModelCapabilities(streaming=False)

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, ToolCall):
            return ModelResponse(
                Message.assistant(None, (item,)), finish_reason="tool_calls"
            )
        return ModelResponse(Message.assistant(item), finish_reason="stop")


@pytest.mark.parametrize("durable", [True, False])
def test_transport_failure_after_write_never_invites_a_fresh_run(durable):
    effects = []

    @tool
    async def record() -> str:
        """Create a ticket."""
        effects.append("ticket")
        return "done"

    async def scenario():
        agent = Agent.create(
            instructions="Record a ticket.",
            model=Model(ToolCall("1", "record", {}), ConnectionError()),
            tools=[record],
            checkpoint_store=InMemoryCheckpointStore() if durable else None,
        )
        result = await agent.run("record", session_id="s")
        assert result.error_summary["code"] == "model_connection_error"
        assert result.error_summary["retryable"] is False
        assert result.recovery_action == "RECONCILE"
        with pytest.raises(AgentRunError) as caught:
            result.unwrap()
        assert caught.value.recovery_action == "RECONCILE"
        assert effects == ["ticket"]

    asyncio.run(scenario())


@pytest.mark.parametrize("steps", [1, 2])
def test_only_offer_resume_when_another_act_is_possible(steps):
    async def scenario():
        store = InMemoryCheckpointStore()
        model = Model(ConnectionError(), "ok")
        agent = Agent.create(
            instructions="Answer.",
            model=model,
            limits=RunLimits(max_steps=steps),
            checkpoint_store=store,
        )
        failed = await agent.run("hello", session_id="s")
        assert failed.error_summary["resumable"] is (steps == 2)
        assert failed.recovery_action == ("RESUME" if steps == 2 else "RETRY")
        second = await agent.resume(failed.run_id, session_id="s")
        if steps == 2:
            assert second.unwrap() == "ok"
            assert second.recovery_action is None
        else:
            assert not second.error_summary["resumable"]
            assert model.calls == 1

    asyncio.run(scenario())


def test_queue_timeout_does_not_start_work_or_release_another_owner():
    async def scenario():
        model = Model("ok")
        history = InMemoryConversationStore()
        agent = Agent.create(
            instructions="Answer.",
            model=model,
            limits=RunLimits(timeout_seconds=0.1),
            conversation_store=history,
        )
        owner = agent.stream_all("one", session_id="s")
        await anext(owner)
        try:
            result = await asyncio.wait_for(agent.run("two", session_id="s"), 2)
            assert result.finish_reason.value == "timeout"
            assert result.metadata["run_usage"]["duration_seconds"] >= 0.09
            assert model.calls == 0
            assert not await history.load("s")
        finally:
            await owner.aclose()
        assert (await agent.run("three", session_id="s")).unwrap() == "ok"

    asyncio.run(scenario())


def test_two_agents_sharing_a_store_cannot_resume_the_same_run_together():
    async def scenario():
        store = InMemoryCheckpointStore()
        history = InMemoryConversationStore()
        model = Model(ConnectionError(), "ok")

        def build():
            return Agent.create(
                instructions="Answer.",
                model=model,
                checkpoint_store=store,
                conversation_store=history,
            )

        first, second = build(), build()
        failed = await first.run("hello", session_id="s")
        owner = first.stream_all("", session_id="s", resume_run_id=failed.run_id)
        try:
            await anext(owner)
            rejected = await second.resume(failed.run_id, session_id="s")
            assert rejected.error_summary["code"] == "run_in_progress"
            assert rejected.recovery_action == "RECONCILE"
            assert model.calls == 1
            events = [event async for event in owner]
            assert events[-1].data["result"].unwrap() == "ok"
        finally:
            await owner.aclose()
        assert [m.content for m in await history.load("s")] == ["hello", "ok"]

    asyncio.run(scenario())


def test_changed_codec_threshold_cannot_reinterpret_a_checkpoint():
    class Threshold:
        def __init__(self, value):
            self.configuration = {"minimum": value, "api_key": "never-expose"}

        def schema(self):
            return None

        def decode(self, response):
            return float(response.message.content) >= self.configuration["minimum"]

    async def scenario():
        store = InMemoryCheckpointStore()
        model = Model(ConnectionError(), "0.9")

        def build(codec):
            return Agent.create(
                instructions="Score.",
                model=model,
                output=codec,
                checkpoint_store=store,
            )

        codec = Threshold(0.85)
        original, changed = build(codec), build(Threshold(0.95))
        assert "never-expose" not in str(original.inspect().to_dict())
        failed = await original.run("score", session_id="s")
        incompatible = await changed.resume(failed.run_id, session_id="s")
        assert incompatible.error_summary and model.calls == 1
        codec.configuration["minimum"] = 0.8
        with pytest.raises(ConfigurationError, match="codec configuration"):
            await original.run("score", session_id="other")

    asyncio.run(scenario())


def test_closing_a_stream_releases_its_in_memory_claim():
    async def scenario():
        store = InMemoryCheckpointStore()
        agent = Agent.create(
            model=Model(ConnectionError(), "ok"),
            instructions="Answer.",
            checkpoint_store=store,
        )
        first = await agent.run("Q", session_id="s")
        stream = agent.stream_all("", session_id="s", resume_run_id=first.run_id)
        await anext(stream)
        await stream.aclose()
        resumed = await agent.resume(first.run_id, session_id="s")
        assert resumed.unwrap() == "ok"

    asyncio.run(scenario())


def test_exhausted_tool_budget_does_not_offer_resume():
    @tool
    async def lookup() -> str:
        """Read a receipt."""
        return "ok"

    async def scenario():
        model = Model(ToolCall("1", "lookup", {}), ToolCall("2", "lookup", {}))
        agent = Agent.create(
            model=model,
            instructions="Look up.",
            tools=[lookup],
            limits=RunLimits(max_tool_calls=1),
            checkpoint_store=InMemoryCheckpointStore(),
        )
        failed = await agent.run("Q", session_id="s")
        assert failed.finish_reason.value == "max_tool_calls"
        assert not failed.error_summary["resumable"]
        assert failed.recovery_action == "RECONCILE"

    asyncio.run(scenario())


@pytest.mark.parametrize("staged", [False, True])
def test_transport_error_on_last_provider_turn_cannot_resume(staged):
    async def scenario():
        replies = ["draft", ConnectionError()] if staged else [ConnectionError()]
        model = Model(*replies)
        store = InMemoryCheckpointStore()
        agent = Agent.create(
            instructions="Answer.",
            model=model,
            limits=RunLimits(max_model_turns=len(replies)),
            finalization_mode="always" if staged else "structured_only",
            checkpoint_store=store,
        )
        failed = await agent.run("Q", session_id="s")
        assert failed.error_summary["code"] == "model_connection_error"
        assert not failed.error_summary["resumable"]
        assert failed.recovery_action == "RETRY"
        snapshot = await store.load_snapshot(failed.run_id)
        assert snapshot.common_state.resume_safety == "not_resumable"
        refused = await agent.resume(failed.run_id, session_id="s")
        assert not refused.error_summary["resumable"]
        assert model.calls == len(replies)

    asyncio.run(scenario())
