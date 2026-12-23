"""Public JSON, history and resumed outputs must agree."""

import asyncio

import pytest
from pydantic import BaseModel, Field

from moduagent import (
    Agent,
    EventType,
    InMemoryCheckpointStore,
    InMemoryConversationStore,
    ResultValidator,
)
from test_result_validation_v070 import Model


class History(InMemoryConversationStore):
    offline = False

    async def append_once(self, *args, **kwargs):
        if self.offline:
            raise ConnectionError("simulated history outage")
        return await super().append_once(*args, **kwargs)


@pytest.mark.parametrize("staged", [True, False])
@pytest.mark.parametrize("offline", [True, False])
def test_one_accepted_value(staged, offline):
    values = iter([1, 2])
    checks = []

    class Quantity(BaseModel):
        count: int = Field(default_factory=lambda: next(values))

    def accept(value, context):
        checks.append(value.count)
        return value.count == 1

    async def scenario():
        history = History()
        history.offline = offline
        checkpoints = InMemoryCheckpointStore()
        raw = '{"ignored":"private"}'
        model = Model("draft", raw) if staged else Model(raw)
        agent = Agent.create(
            instructions="Answer.",
            model=model,
            output=Quantity,
            validators=[ResultValidator("quantity", "1", accept)],
            finalization_mode="always" if staged else "structured_only",
            checkpoint_store=checkpoints,
            conversation_store=history,
        )
        events = [e async for e in agent.stream("Q", session_id="s")]
        result = events[-1].data["result"]
        if offline:
            assert [e.type for e in events] == [EventType.RUN_FAILED]
            assert result.recovery_action == "RESUME"
            history.offline = False
            result = await agent.resume(result.run_id, session_id="s")
        else:
            assert events[0].data["delta"] == '{"count":1}'
        assert result.unwrap().count == 1
        assert result.messages[-1].content == '{"count":1}'
        assert (await history.load("s"))[-1].content == '{"count":1}'
        assert model.calls == (2 if staged else 1)
        assert checks == [1]

    asyncio.run(scenario())


def test_close_at_terminal_keeps_the_completed_run_deleted():
    async def scenario():
        store = InMemoryCheckpointStore()
        agent = Agent.create(
            model=Model("ok"), instructions="Answer.", checkpoint_store=store
        )
        stream = agent.stream("Q", session_id="s")
        async for event in stream:
            if event.type is EventType.RUN_COMPLETED:
                break
        assert event.type is EventType.RUN_COMPLETED
        await stream.aclose()
        assert await store.load_snapshot(event.run_id) is None

    asyncio.run(scenario())
