"""Cross-engine invariants for the public Agent API and interrupted runs."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel

from moduagent import (
    Agent,
    EventType,
    FinishReason,
    InMemoryCheckpointStore,
    InMemoryConversationStore,
    Message,
    ModelCapabilities,
    ModelChunk,
    ModelResponse,
    RunLimits,
    RuntimeBindings,
)


class Answer(BaseModel):
    code: int


class ScriptedModel:
    capabilities = ModelCapabilities()

    def __init__(self, *answers: str, reason: str = "stop") -> None:
        self.answers = iter(answers)
        self.reason = reason
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        return ModelResponse(
            Message.assistant(next(self.answers)), finish_reason=self.reason
        )

    async def stream(self, request):
        response = await self.complete(request)
        yield ModelChunk(delta=response.message.content)
        yield ModelChunk(response=response)


@pytest.mark.parametrize("streaming", [False, True])
def test_validation_precedes_all_publication(streaming: bool) -> None:
    async def scenario() -> None:
        invalid = '{"code":"invalid"}'
        model = ScriptedModel(invalid, '{"code":1}')
        store = InMemoryConversationStore()
        checkpoints = InMemoryCheckpointStore()
        agent = Agent.create(
            model=model,
            instructions="answer",
            output=Answer,
            conversation_store=store,
            checkpoint_store=checkpoints,
        )
        if streaming:
            events = [e async for e in agent.stream("Q1", session_id="s")]
            assert [e.type for e in events] == [EventType.RUN_FAILED]
            result = events[-1].data["result"]
        else:
            result = await agent.run("Q1", session_id="s")
        assert result.error_summary["code"] == "output_validation_failed"
        assert invalid not in [m.content for m in result.messages]
        assert await store.load("s") == [Message.user("Q1")]
        snapshot = await checkpoints.load_snapshot(result.run_id)
        assert snapshot is not None
        assert snapshot.finalization_markers.response is None
        assert invalid not in [m.get("content") for m in snapshot.common_state.messages]
        assert invalid not in [
            m.get("content") for m in snapshot.common_state.new_messages
        ]
        assert await agent.ask("Q2", session_id="s") == Answer(code=1)
        assert invalid not in [m.content for m in model.requests[-1].messages]

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["structured_only", "always"])
def test_resume_after_append_reuses_answer_and_exact_batch(mode: str) -> None:
    class Checkpoints(InMemoryCheckpointStore):
        latest = None

        async def save_snapshot(self, snapshot):
            await super().save_snapshot(snapshot)
            self.latest = snapshot.run_id

    class History(InMemoryConversationStore):
        at_append = None

        async def append_once(self, session_id, idempotency_key, messages):
            added = await super().append_once(session_id, idempotency_key, messages)
            if added and any(m.role.value == "assistant" for m in messages):
                self.at_append = await checkpoints.load_snapshot(checkpoints.latest)
            return added

    checkpoints = Checkpoints()
    store = History()
    answers = ("draft", "A", "B") if mode == "always" else ("A", "B")
    model = ScriptedModel(*answers)

    def new_agent() -> Agent:
        return Agent.create(
            model=model,
            instructions="answer",
            finalization_mode=mode,
            checkpoint_store=checkpoints,
            conversation_store=store,
        )

    async def scenario() -> None:
        first = await new_agent().run("Q", session_id="s")
        assert first.output == "A"
        assert store.at_append is not None
        calls = len(model.requests)
        # Simulate a hard stop after the append but before the next write.
        # Recreate the Agent with the durable state visible at that instant.
        await checkpoints.save_snapshot(store.at_append)
        resumed = await new_agent().resume(first.run_id, session_id="s")
        assert resumed.output == "A"
        assert len(model.requests) == calls
        assert [m.content for m in await store.load("s")] == ["Q", "A"]

    asyncio.run(scenario())


def test_unacknowledged_checkpoint_never_advertises_resume() -> None:
    class Offline(InMemoryCheckpointStore):
        async def save_snapshot(self, snapshot):
            raise OSError("offline")

    async def scenario() -> None:
        store = Offline()
        model = ScriptedModel("unused")
        agent = Agent.create(model=model, instructions="answer", checkpoint_store=store)
        result = await agent.run("Q", session_id="s")
        assert result.error_summary["code"] == "persistence_failed"
        assert not result.error_summary["resumable"]
        assert await store.load_snapshot(result.run_id) is None
        assert not model.requests

    asyncio.run(scenario())


def test_old_snapshot_does_not_acknowledge_a_later_failed_write() -> None:
    class Store(InMemoryCheckpointStore):
        offline = False

        async def save_snapshot(self, snapshot):
            if self.offline:
                raise OSError("offline")
            await super().save_snapshot(snapshot)

    class Model(ScriptedModel):
        async def complete(self, request):
            store.offline = True
            return await super().complete(request)

    store = Store()

    async def scenario() -> None:
        history = InMemoryConversationStore()
        agent = Agent.create(
            model=Model("A"),
            instructions="Q",
            checkpoint_store=store,
            conversation_store=history,
        )
        result = await agent.run("Q", session_id="s")
        assert result.error_summary["code"] == "persistence_failed"
        assert not result.error_summary["resumable"]
        assert await store.load_snapshot(result.run_id) is not None
        assert await history.load("s") == []

    asyncio.run(scenario())


@pytest.mark.parametrize("reason", ["length", "max_tokens", "timeout"])
def test_truncated_stream_is_not_public(reason: str) -> None:
    async def scenario() -> None:
        model = ScriptedModel("partial", reason=reason)
        agent = Agent.create(model=model, instructions="answer")
        events = [e async for e in agent.stream("Q")]
        assert [e.type for e in events] == [EventType.RUN_FAILED]
        result = events[-1].data["result"]
        assert result.error_summary["code"] == "model_output_incomplete"

    asyncio.run(scenario())


def test_normalized_answer_wins_over_inconsistent_deltas() -> None:
    class Inconsistent(ScriptedModel):
        async def stream(self, request):
            yield ModelChunk(delta="discarded")
            yield ModelChunk(response=await self.complete(request))

    async def scenario() -> None:
        agent = Agent.create(model=Inconsistent("accepted"), instructions="answer")
        events = [e async for e in agent.stream("Q")]
        assert [e.type for e in events] == [
            EventType.MODEL_DELTA,
            EventType.RUN_COMPLETED,
        ]
        assert events[0].data["delta"] == events[1].data["result"].output == "accepted"

    asyncio.run(scenario())


def test_deadline_cancels_pending_identity_provider() -> None:
    async def scenario() -> None:
        stopped = asyncio.Event()

        async def resolve():
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        model = ScriptedModel("unused")
        agent = Agent.create(
            model=model,
            instructions="answer",
            runtime_bindings=RuntimeBindings(tenant_context_provider=resolve),
            limits=RunLimits(timeout_seconds=0.05),
        )
        result = await asyncio.wait_for(agent.run("Q"), timeout=2.0)
        assert stopped.is_set()
        assert result.finish_reason is FinishReason.TIMEOUT
        assert result.error_summary["code"] == "run_timeout"
        assert not model.requests

    asyncio.run(scenario())


class ResponseCodec:
    replay_fields = ("finish_reason", "token_counts")

    def schema(self):
        return None

    def decode(self, response):
        return (
            response.message.content,
            response.finish_reason,
            response.usage.input_tokens,
            response.usage.output_tokens,
            response.usage.total_tokens,
        )


class RecordingStore(InMemoryCheckpointStore):
    def __init__(self):
        super().__init__()
        self.answers = []

    async def save_snapshot(self, snapshot):
        await super().save_snapshot(snapshot)
        if snapshot.finalization_markers.response is not None:
            self.answers.append(snapshot)


class DetailedModel(ScriptedModel):
    async def complete(self, request):
        response = await super().complete(request)
        return ModelResponse(
            response.message,
            usage={"input_tokens": 7, "output_tokens": 2},
            finish_reason="stop",
            provider_metadata={"extra": "must-not-copy"},
        )


@pytest.mark.parametrize("mode", ["structured_only", "always"])
def test_codec_replays_exact_response_at_every_answer_checkpoint(mode):
    async def scenario():
        store = RecordingStore()
        model = DetailedModel("A", "A")
        history = InMemoryConversationStore()

        def create():
            return Agent.create(
                model=model,
                instructions="answer",
                output=ResponseCodec(),
                finalization_mode=mode,
                checkpoint_store=store,
                conversation_store=history,
            )

        first = await create().run("Q", session_id="s")
        assert first.output == ("A", "stop", 7, 2, 9)
        snapshots = tuple(store.answers)
        assert len(snapshots) == (3 if mode == "always" else 1)
        calls = len(model.requests)
        for snapshot in snapshots:
            assert "must-not-copy" not in str(snapshot.to_dict())
            assert snapshot.common_state.resume_safety == "resumable"
            await store.save_snapshot(type(snapshot).from_dict(snapshot.to_dict()))
            resumed = await create().resume(first.run_id, session_id="s")
            assert resumed.output == first.output
            assert len(model.requests) == calls
        assert [m.content for m in await history.load("s")] == ["Q", "A"]

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["structured_only", "always"])
@pytest.mark.parametrize("fields", [None, ("provider_metadata",)])
def test_undeclared_or_unsupported_output_requires_manual_recovery(mode, fields):
    class OpaqueCodec(ResponseCodec):
        replay_fields = fields

    async def scenario():
        store = RecordingStore()
        model = DetailedModel("A", "A")
        agent = Agent.create(
            model=model,
            instructions="answer",
            output=OpaqueCodec(),
            finalization_mode=mode,
            checkpoint_store=store,
        )
        first = await agent.run("Q", session_id="s")
        assert first.output == ("A", "stop", 7, 2, 9)
        assert store.answers
        for snapshot in tuple(store.answers):
            assert snapshot.common_state.resume_safety == "manual_required"
            await store.save_snapshot(snapshot)
            resumed = await agent.resume(first.run_id, session_id="s")
            assert resumed.finish_reason is FinishReason.ERROR
            assert not resumed.error_summary["resumable"]
        assert len(model.requests) == (2 if mode == "always" else 1)

    asyncio.run(scenario())


def test_missing_codec_fields_cannot_overwrite_the_source_snapshot():
    from dataclasses import replace

    async def scenario():
        store = RecordingStore()
        agent = Agent.create(
            model=DetailedModel("A"),
            instructions="answer",
            output=ResponseCodec(),
            checkpoint_store=store,
        )
        first = await agent.run("Q", session_id="s")
        source = store.answers[0]
        policy = dict(source.common_state.compatibility_policy_state)
        del policy["_moduagent_output_replay"]
        old = replace(
            source,
            common_state=replace(
                source.common_state, compatibility_policy_state=policy
            ),
        )
        await store.save_snapshot(old)
        resumed = await agent.resume(first.run_id, session_id="s")
        assert resumed.finish_reason is FinishReason.ERROR
        assert not resumed.error_summary["resumable"]
        assert await store.load_snapshot(first.run_id) == old

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["begin", "decide"])
def test_deadline_cancels_standard_policy(phase):
    from moduagent import AgentConfig
    from moduagent.decision.standard import StandardDecisionPolicy

    async def scenario():
        stopped = asyncio.Event()

        async def stall(*args):
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        policy = StandardDecisionPolicy()
        setattr(policy, phase, stall)
        agent = Agent(
            config=AgentConfig("slow", "answer", limits=RunLimits(timeout_seconds=0.1)),
            model=ScriptedModel("A"),
            decision_policy=policy,
        )
        result = await asyncio.wait_for(agent.run("Q"), 1)
        assert result.finish_reason is FinishReason.TIMEOUT
        assert stopped.is_set()

    asyncio.run(scenario())


def test_initial_snapshot_is_complete_and_resume_skips_policy_begin():
    from moduagent import AgentConfig
    from moduagent.decision.standard import StandardDecisionPolicy

    class Once(StandardDecisionPolicy):
        begins = 0

        async def begin(self, context):
            self.begins += 1
            await super().begin(context)

    class Store(InMemoryCheckpointStore):
        initial = None

        async def save_snapshot(self, snapshot):
            await super().save_snapshot(snapshot)
            if self.initial is None:
                self.initial = snapshot

    async def scenario():
        store = Store()
        policy = Once()

        def create():
            return Agent(
                config=AgentConfig("initial", "answer"),
                model=ScriptedModel("A"),
                decision_policy=policy,
                checkpoint_store=store,
            )

        events = [e async for e in create().stream_all("Q", session_id="s")]
        assert [
            e.data["boundary"] for e in events if e.type is EventType.CHECKPOINT_SAVED
        ] == ["initialized", "before_model", "before_model", "finalization_response"]
        initial = store.initial
        assert initial.common_state.compatibility_policy_state[
            "_moduagent_engine_initialized"
        ]
        await store.save_snapshot(initial)
        # At initialization the conversation store was still empty.
        result = await create().resume(initial.run_id, session_id="s")
        assert result.finish_reason is FinishReason.COMPLETED
        assert policy.begins == 1

    asyncio.run(scenario())
