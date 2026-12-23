"""A reviewed call is bound to one run, one session and one tool batch."""

import asyncio
import json

import pytest

from moduagent import (
    Agent,
    ApprovalError,
    ApprovalPolicy,
    EventType,
    ExecutionPolicy,
    FinishReason,
    InMemoryApprovalStore,
    InMemoryCheckpointStore,
    InMemoryConversationStore,
    SQLiteApprovalStore,
    ToolCall,
    tool,
)
from moduagent.errors import ConfigurationError
from test_execution_policy_v090 import Model, completed, plan


class Scenario:
    def __init__(self, mode="standard"):
        self.mode = mode
        self.writes = []
        self.checkpoints = InMemoryCheckpointStore()
        self.history = InMemoryConversationStore()
        self.reviews = InMemoryApprovalStore()
        call = ToolCall("tool-1", "record", {"value": "private-argument"})
        if mode == "plan":
            payload = json.loads(plan("first"))
            payload["steps"][0]["allowed_tools"] = ["record"]
            self.model = Model(json.dumps(payload), call, completed("first"), "ok")
        else:
            self.model = Model(call, "ok")

    def build(self, *, version="1", store=None, ttl=600):
        @tool
        async def record(value: str) -> str:
            """Record the inspected value."""
            self.writes.append(value)
            return "saved"

        return Agent.create(
            instructions="Record.",
            model=self.model,
            tools=[record],
            execution=self.mode,
            execution_policy=ExecutionPolicy(
                "review",
                version,
                approval=ApprovalPolicy(
                    store or self.reviews, tools=("record",), ttl_seconds=ttl
                ),
            ),
            checkpoint_store=self.checkpoints,
            conversation_store=self.history,
        )


@pytest.mark.parametrize("mode", ["standard", "plan"])
@pytest.mark.parametrize("stream", [False, True])
def test_pending_resume_approval_and_no_replay(mode, stream):
    async def scenario():
        s = Scenario(mode)
        agent = s.build()
        if stream:
            events = [e async for e in agent.stream("Q", session_id="s")]
            assert [e.type for e in events] == [EventType.RUN_PAUSED]
            assert "private-argument" not in repr(events)
            first = events[-1].data["result"]
        else:
            first = await agent.run("Q", session_id="s")
        assert first.finish_reason is FinishReason.WAITING_FOR_APPROVAL, first
        assert first.recovery_action == "AWAIT_APPROVAL"
        assert first.output is None
        assert not first.error_summary
        assert first.run_usage["tool_calls"] == 0
        assert "private-argument" not in repr(first)
        request = await s.reviews.get(first.approval_id)
        assert request.calls[0].arguments["value"] == "private-argument"
        assert not await s.history.load("s")
        snapshot = await s.checkpoints.load_snapshot(first.run_id)
        assert "private-argument" not in snapshot.to_json()
        turns = len(s.model.requests)
        pending = await s.build().resume(first.run_id, session_id="s")
        assert pending.approval_id == first.approval_id, pending
        assert len(s.model.requests) == turns
        assert not s.writes
        await s.reviews.decide(first.approval_id, approved=True, reviewer="reviewer")
        result = await s.build().resume(first.run_id, session_id="s")
        assert result.unwrap() == "ok"
        assert s.writes == ["private-argument"]
        assert result.run_usage["tool_calls"] == 1
        assert len(s.model.requests) == turns + (2 if mode == "plan" else 1)
        assert [m.content for m in await s.history.load("s")] == ["Q", "ok"]
        assert (await s.reviews.get(first.approval_id)).status == "consumed"
        await s.checkpoints.save_snapshot(snapshot)
        duplicate = await s.build().resume(first.run_id, session_id="s")
        assert duplicate.recovery_action == "RECONCILE"
        assert len(duplicate.reconciliation_keys) == 1
        assert duplicate.error_summary["code"] == "approval_conflict"
        assert s.writes == ["private-argument"]
        s.reviews.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("action", ["rejected", "expired", "mismatch", "changed"])
def test_only_the_reviewed_input_is_eligible(action, monkeypatch):
    async def scenario():
        s = Scenario()
        first = await s.build().run("Q", session_id="s", user_context={"org": "a"})
        ticket = await s.reviews.get(first.approval_id)
        await s.reviews.decide(
            ticket.approval_id, approved=action != "rejected", reviewer="reviewer"
        )
        if action == "expired":
            monkeypatch.setattr(
                "moduagent.approvals.time.time", lambda: ticket.expires_at
            )
        if action == "changed":
            original = s.reviews.get

            async def changed(key):
                req = await original(key)
                req.calls[0].arguments["value"] = "changed"
                return req

            monkeypatch.setattr(s.reviews, "get", changed)
        ctx = {"org": "b" if action == "mismatch" else "a"}
        result = await s.build().resume(first.run_id, session_id="s", user_context=ctx)
        expected = "mismatch" if action == "changed" else action
        assert result.error_summary["code"] == f"approval_{expected}"
        assert result.recovery_action == "STOP"
        assert not s.writes and len(s.model.requests) == 1
        assert not await s.history.load("s")
        s.reviews.close()

    asyncio.run(scenario())


def test_sqlite_restart_and_single_use_across_connections(tmp_path):
    async def scenario():
        path = tmp_path / "review.db"
        s = Scenario()
        db = SQLiteApprovalStore(path)
        first = await s.build(store=db).run("Q", session_id="s")
        db.close()
        a, b = SQLiteApprovalStore(path), SQLiteApprovalStore(path)
        key = first.approval_id
        outcomes = await asyncio.gather(
            a.decide(key, approved=True, reviewer="a"),
            b.decide(key, approved=True, reviewer="b"),
            return_exceptions=True,
        )
        assert outcomes.count(None) == 1
        assert sum(isinstance(e, ApprovalError) for e in outcomes) == 1
        assert (await a.get(key)).reviewer in {"a", "b"}
        results = await asyncio.gather(
            a.consume(key), b.consume(key), return_exceptions=True
        )
        assert results.count(None) == 1
        assert sum(isinstance(e, ApprovalError) for e in results) == 1
        result = await s.build(store=a).resume(first.run_id, session_id="s")
        assert result.recovery_action == "RECONCILE"
        assert not s.writes
        a.close()
        b.close()
        s.reviews.close()

    asyncio.run(scenario())


def test_changed_policy_session_or_untrusted_approval_cannot_consume():
    async def scenario():
        s = Scenario()
        first = await s.build().run("Q", session_id="s")
        for agent, session, user in (
            (s.build(version="2"), "s", {}),
            (s.build(), "wrong", {}),
            (s.build(), "s", {"approved": True}),
        ):
            result = await agent.resume(
                first.run_id, session_id=session, user_context=user
            )
            assert result.error_summary
            assert not s.writes
        assert (await s.reviews.get(first.approval_id)).status == "pending"
        await s.reviews.decide(first.approval_id, approved=True, reviewer="alice")
        approved = await s.build().resume(first.run_id, session_id="s")
        assert approved.unwrap() == "ok"
        s.reviews.close()

    asyncio.run(scenario())


def test_failed_pause_checkpoint_is_never_reported_as_waiting():
    class Fail(InMemoryCheckpointStore):
        async def save_snapshot(self, snapshot):
            if snapshot.common_state.status == "waiting_for_approval":
                raise RuntimeError("private details")
            await super().save_snapshot(snapshot)

    async def scenario():
        s = Scenario()
        s.checkpoints = Fail()
        first = await s.build().run("Q", session_id="s")
        assert first.error_summary["code"] == "persistence_failed"
        assert first.approval_id is None
        assert not s.writes
        s.reviews.close()

    asyncio.run(scenario())


def test_invalid_approval_configuration_is_rejected_at_creation():
    db = InMemoryApprovalStore()
    with pytest.raises(ConfigurationError):
        ApprovalPolicy(db, ttl_seconds=0)
    with pytest.raises(ConfigurationError):
        ApprovalPolicy(db, tools="record")
    for kwargs in ({}, {"checkpoint_store": InMemoryCheckpointStore()}):
        with pytest.raises(ConfigurationError):
            Agent.create(
                model=Model(),
                instructions="Q",
                execution_policy=ExecutionPolicy(
                    "gate", "1", approval=ApprovalPolicy(db, tools=("missing",))
                ),
                **kwargs,
            )
    db.close()


def test_every_distinct_batch_requires_a_fresh_decision():
    async def scenario():
        s = Scenario()
        s.model = Model(
            ToolCall("a", "record", {"value": "first"}),
            ToolCall("b", "record", {"value": "second"}),
            "ok",
        )
        first = await s.build().run("Q", session_id="s")
        await s.reviews.decide(first.approval_id, approved=True, reviewer="alice")
        second = await s.build().resume(first.run_id, session_id="s")
        assert s.writes == ["first"]
        assert second.approval_id and second.approval_id != first.approval_id
        await s.reviews.decide(second.approval_id, approved=True, reviewer="alice")
        final = await s.build().resume(first.run_id, session_id="s")
        assert final.unwrap() == "ok"
        assert s.writes == ["first", "second"]
        s.reviews.close()

    asyncio.run(scenario())
