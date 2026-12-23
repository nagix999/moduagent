import asyncio
import json

import pytest
from pydantic import BaseModel

import moduagent as m
from test_execution_policy_v090 import Model
from test_tool_approval_v0100 import Scenario


class Answer(BaseModel):
    count: int


class Derived(m.PydanticOutputCodec):
    pass


class Custom:
    def schema(self):
        return None

    def decode(self, response):
        return json.loads(response.message.content)["count"]

    def encode_public(self, output):
        return f"count={output}"


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_publish_decoded_output(staged, custom):
    async def scenario():
        raw = '{"count":7,"draft":"INTERNAL_ONLY"}'
        store = m.InMemoryConversationStore()
        agent = m.Agent.create(
            model=Model("draft", raw) if staged else Model(raw),
            instructions="Report.",
            output=Custom() if custom else Derived(Answer),
            conversation_store=store,
            finalization_mode="always" if staged else "structured_only",
        )
        chunks = [part async for part in agent.stream_text("Q", session_id="s")]
        expected = "count=7" if custom else '{"count":7}'
        assert "".join(chunks) == expected
        history = await store.load("s")
        assert history[-1].content == expected
        assert "INTERNAL_ONLY" not in repr(history)

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["standard", "plan"])
@pytest.mark.parametrize("expired", [True, False])
def test_close_verified_review(mode, expired, monkeypatch):
    async def scenario():
        s = Scenario(mode)
        agent = s.build()
        first = await agent.run("Q", session_id="s")
        if expired:
            ticket = await s.reviews.get(first.approval_id)
            monkeypatch.setattr(
                "moduagent.approvals.time.time", lambda: ticket.expires_at
            )
        else:
            await s.reviews.decide(first.approval_id, approved=False, reviewer="alice")
        result = await agent.resume(first.run_id, session_id="s")
        assert result.recovery_action == "STOP"
        saved = await s.checkpoints.load_snapshot(first.run_id)
        assert saved.common_state.resume_safety == "not_resumable"
        assert saved.common_state.status == "failed"
        assert not await s.history.load("s")
        assert not s.writes
        s.reviews.close()

    asyncio.run(scenario())


def test_nested_context_is_private_per_item():
    async def scenario():
        seen = []

        @m.tool
        async def tag(context: m.ToolExecutionContext) -> str:
            """Add a tag."""
            tags = context.user_context["tags"]
            seen.append(list(tags))
            tags.append(context.session_id)
            return "ok"

        model = Model(
            m.ToolCall("a", "tag", {}), "ok", m.ToolCall("b", "tag", {}), "ok"
        )
        agent = m.Agent.create(model=model, tools=[tag], instructions="Tag.")
        shared = {"tags": []}
        results = await agent.run_many(
            ["a", "b"], user_context=shared, max_concurrency=1
        )
        assert [r.unwrap() for r in results] == ["ok", "ok"]
        assert seen == [[], []] and shared == {"tags": []}

    asyncio.run(scenario())
