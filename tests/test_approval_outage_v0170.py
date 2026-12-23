import asyncio
from contextlib import closing

import moduagent as m
from moduagent.testing import ScriptedModel, ScriptedTool


class Offline(m.InMemoryApprovalStore):
    unavailable = False

    async def get(self, approval_id):
        if self.unavailable:
            raise OSError("private error")
        return await super().get(approval_id)


async def scenario():
    model = ScriptedModel(m.ToolCall("call", "record"), "done")
    tool = ScriptedTool("record", "saved", side_effect_level="write")
    store = m.InMemoryCheckpointStore()
    with closing(Offline()) as reviews:
        agent = m.Agent.create(
            model=model,
            instructions="Record.",
            tools=[tool],
            checkpoint_store=store,
            execution_policy=m.ExecutionPolicy(
                "review", "1", approval=m.ApprovalPolicy(reviews)
            ),
        )
        first = await agent.run("Q", session_id="s")
        before = await store.load_snapshot(first.run_id)
        await reviews.decide(first.approval_id, approved=True, reviewer="test")
        reviews.unavailable = True
        failed = await agent.resume(first.run_id, session_id="s")
        assert failed.error_summary["code"] == "approval_store_failed"
        assert failed.recovery_action == "RESUME"
        assert model.calls == 1 and tool.calls == 0
        assert "private error" not in repr(failed)
        assert before == await store.load_snapshot(first.run_id)
        reviews.unavailable = False
        result = await agent.resume(first.run_id, session_id="s")
        assert result.unwrap() == "done"
        model.assert_exhausted()
        tool.assert_exhausted()


def test_approval_outage_does_not_consume_an_approved_write():
    asyncio.run(scenario())
