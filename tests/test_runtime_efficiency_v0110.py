"""Structural performance checks and public convenience contracts."""

import asyncio
import json
from contextlib import aclosing

import pytest
from pydantic import BaseModel

from moduagent import (
    Agent,
    AgentRunError,
    ApprovalPolicy,
    ExecutionPolicy,
    InMemoryApprovalStore,
    InMemoryCheckpointStore,
    InMemoryConversationStore,
    Message,
    ModelCapabilities,
    ModelResponse,
    PlanAndExecutePolicy,
    PydanticOutputCodec,
    ResultValidator,
    ToolCall,
    ValidationResult,
    tool,
)
from test_execution_policy_v090 import Model


class Output(BaseModel):
    count: int


class Echo:
    capabilities = ModelCapabilities(streaming=False)

    def __init__(self):
        self.active = 0
        self.peak = 0
        self.seen = []

    async def complete(self, request):
        text = request.messages[-1].content
        self.seen.append(text)
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            await asyncio.sleep(0.01 if text == "first" else 0)
            return ModelResponse(Message.assistant(text))
        finally:
            self.active -= 1


def test_one_schema_compilation_and_no_request_data_shared(monkeypatch):
    original = BaseModel.model_json_schema.__func__
    calls = []

    def count(cls, *args, **kwargs):
        if cls is Output:
            calls.append(1)
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(BaseModel, "model_json_schema", classmethod(count))

    async def scenario():
        model = Model(*(['{"count":1}'] * 6))
        agent = Agent.create(model=model, instructions="Count.", output=Output)
        for _ in range(6):
            result = await agent.run("Q")
            assert result.unwrap() == Output(count=1)
            schema = model.requests[-1].output_schema
            assert schema["properties"]["count"]["type"] == "integer"
            schema["properties"]["count"]["type"] = "changed by client"
        assert len(calls) == 1
        Output.model_rebuild(force=True)
        assert (
            agent.runtime.output_codec.schema()["properties"]["count"]["type"]
            == "integer"
        )
        assert len(calls) == 2

    asyncio.run(scenario())


def test_plan_schema_isolated_and_custom_generators_remain_dynamic():
    schema = PlanAndExecutePolicy.step_result_schema()
    schema["properties"].clear()
    assert "status" in PlanAndExecutePolicy.step_result_schema()["properties"]

    calls = []

    class Dynamic(Output):
        @classmethod
        def model_json_schema(cls, *args, **kwargs):
            calls.append(1)
            return {"iteration": len(calls)}

    codec = PydanticOutputCodec(Dynamic)
    assert codec.schema()["iteration"] == 1
    assert codec.schema()["iteration"] == 2


def test_bounded_ordered_batch_uses_independent_sessions_and_partial_results():
    async def scenario():
        model = Echo()
        store = InMemoryConversationStore()
        agent = Agent.create(
            model=model,
            instructions="Echo.",
            conversation_store=store,
            validators=[ResultValidator("filter", "1", lambda x, ctx: x != "blocked")],
        )
        inputs = ["first", "blocked", "third", "fourth"]
        results = await agent.run_many(inputs, max_concurrency=2)
        assert model.peak == 2
        assert len(model.seen) == len(inputs)
        assert [r.output for r in results] == ["first", None, "third", "fourth"]
        assert results[1].error_summary["code"] == "result_rejected"
        assert len({r.session_id for r in results}) == 4
        assert len({r.run_id for r in results}) == 4
        for text, result in zip(inputs, results):
            assert result.session_id
            messages = await store.load(result.session_id)
            assert messages[0].content == text
        explicit = await agent.run_many(["x", "y"], session_ids=["a", "b"])
        assert [r.session_id for r in explicit] == ["a", "b"]
        assert await agent.run_many([]) == []

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "texts, options",
    [
        ("hello", {}),
        (["a", None], {}),
        (["a"], {"max_concurrency": 0}),
        (["a"], {"max_concurrency": True}),
        (["a"], {"session_ids": "s"}),
        (["a", "b"], {"session_ids": ["s", "s"]}),
        (["a", "b"], {"session_ids": ["s"]}),
        (["a", "b"], {"session_ids": ["s", ""]}),
    ],
)
def test_batch_preflight_prevents_partial_start(texts, options):
    model = Echo()
    agent = Agent.create(model=model, instructions="Echo.")
    with pytest.raises((TypeError, ValueError)):
        asyncio.run(agent.run_many(texts, **options))
    assert not model.seen


def test_batch_cancellation_unwinds_active_workers():
    async def scenario():
        ready = asyncio.Event()
        active = set()

        class Block(Echo):
            async def complete(self, request):
                text = request.messages[-1].content
                self.seen.append(text)
                active.add(text)
                if len(active) == 3:
                    ready.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    active.remove(text)

        model = Block()
        agent = Agent.create(model=model, instructions="Q")
        task = asyncio.create_task(
            agent.run_many([str(index) for index in range(200)], max_concurrency=3)
        )
        await asyncio.wait_for(ready.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(model.seen) == 3
        assert not active
        assert not agent.runtime._session_locks

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["always", "structured_only"])
def test_text_stream_only_exposes_public_validated_json(mode):
    async def scenario():
        raw = '{"count":1,"ignored":"secret"}'
        model = Model("private draft", raw) if mode == "always" else Model(raw)
        agent = Agent.create(
            model=model,
            instructions="Count.",
            output=Output,
            stream_visibility="all",
            finalization_mode=mode,
        )
        chunks = [chunk async for chunk in agent.stream_text("Q")]
        assert json.loads("".join(chunks)) == {"count": 1}

    asyncio.run(scenario())


def test_stream_text_falls_back_for_nonstreaming_clients_and_raises_on_failure():
    async def scenario():
        agent = Agent.create(model=Echo(), instructions="Q")
        assert [v async for v in agent.stream_text("hello")] == ["hello"]
        rejected = Agent.create(
            model=Model("secret"),
            instructions="Q",
            validators=[
                ResultValidator(
                    "fail", "1", lambda x, ctx: ValidationResult(False, "invalid")
                )
            ],
        )
        chunks = []
        with pytest.raises(AgentRunError) as caught:
            async for value in rejected.stream_text("Q"):
                chunks.append(value)
        assert not chunks
        assert caught.value.code == "result_rejected"
        assert caught.value.validation_code == "invalid"
        assert caught.value.validation_action == "stop"

    asyncio.run(scenario())


def test_stream_text_closes_run_on_early_exit():
    async def scenario():
        agent = Agent.create(model=Model("one", "two"), instructions="Echo.")
        async with aclosing(agent.stream_text("Q", session_id="s")) as stream:
            assert await anext(stream) == "one"
        assert not agent.runtime._session_locks
        assert await agent.ask("Q", session_id="s") == "two"

    asyncio.run(scenario())


def test_batch_and_text_helpers_keep_approval_recoverable():
    async def scenario():
        reviews = InMemoryApprovalStore()
        writes = []

        @tool
        async def save() -> str:
            """Save an approved test record."""
            writes.append("saved")
            return "saved"

        model = Model(ToolCall("a", "save", {}), "one", ToolCall("b", "save", {}))
        agent = Agent.create(
            model=model,
            instructions="Save.",
            tools=[save],
            execution_policy=ExecutionPolicy(
                "review", "1", approval=ApprovalPolicy(reviews)
            ),
            checkpoint_store=InMemoryCheckpointStore(),
        )
        (first,) = await agent.run_many(["Q"])
        assert first.approval_id and not writes
        await reviews.decide(first.approval_id, approved=True, reviewer="alice")
        result = await agent.resume(first.run_id, session_id=first.session_id)
        assert result.unwrap() == "one"
        with pytest.raises(AgentRunError) as caught:
            async for _ in agent.stream_text("Q", session_id="s"):
                pytest.fail("pending tools cannot emit answer text")
        assert (
            caught.value.approval_id
            and caught.value.recovery_action == "AWAIT_APPROVAL"
        )
        assert (await reviews.get(caught.value.approval_id)).status == "pending"
        assert len(writes) == 1
        reviews.close()

    asyncio.run(scenario())
