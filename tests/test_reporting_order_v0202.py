import asyncio
from contextlib import closing
from dataclasses import replace

import pytest

import moduagent as m
from moduagent.testing import RunReport, ScriptedModel, ScriptedTool, verify_scenario

COUNTERS = {
    "tool_requests",
    "tool_invocations",
    "tool_failures",
    "tool_successes",
    "tool_rejected",
}


@pytest.mark.parametrize("legacy", [True, False])
def test_cumulative_counts_across_two_approvals(legacy):
    async def scenario():
        store = m.InMemoryCheckpointStore()
        model = ScriptedModel(
            m.ToolCall("a", "lookup"),
            m.ToolCall("b", "save"),
            m.ToolCall("c", "save"),
            "done",
        )
        read = ScriptedTool("lookup", "ok", side_effect_level="read")
        save = ScriptedTool("save", "ok", "ok", side_effect_level="write")
        with closing(m.InMemoryApprovalStore()) as reviews:
            agent = m.Agent.create(
                instructions="Check and save.",
                model=model,
                tools=[read, save],
                checkpoint_store=store,
                execution_policy=m.ExecutionPolicy(
                    "demo", "1", approval=m.ApprovalPolicy(reviews, tools=("save",))
                ),
            )
            first = await agent.run("go", session_id="s")
            snapshot = await store.load_snapshot(first.run_id)
            if legacy:
                common = snapshot.common_state
                state = dict(common.compatibility_policy_state)
                del state["_moduagent_tool_counts"]
                common = replace(common, compatibility_policy_state=state)
                await store.save_snapshot(replace(snapshot, common_state=common))
            await reviews.decide(first.approval_id, approved=True, reviewer="test")
            second = await agent.resume(first.run_id, session_id="s")
            assert second.approval_id and save.calls == 1
            assert second.run_usage.get("tool_invocations") == (None if legacy else 2)
            await reviews.decide(second.approval_id, approved=True, reviewer="test")
            result = await agent.resume(first.run_id, session_id="s")
        assert result.unwrap() == "done"
        assert read.calls == 1 and save.calls == 2
        assert result.run_usage["tool_calls"] == 3
        report = RunReport.from_json(RunReport.from_result(result).to_json())
        assert report.tool_order == ("lookup", "save", "save")
        assert verify_scenario(report).ok
        for count in range(4):
            check = verify_scenario(report, tool_invocations=count)
            assert check.ok == (not legacy and count == 3)
        assert verify_scenario(report, tool_order=report.tool_order).ok != legacy
        assert verify_scenario(report, tool_failures=0).ok != legacy
        clean = m.Agent.create(instructions="Reply.", model=ScriptedModel("ok"))
        fresh = await clean.run("Q", store_history=False)
        assert all(fresh.run_usage[key] == 0 for key in COUNTERS)
        for batch in ([fresh, result], [result, fresh]):
            total = m.BatchUsage.from_results(batch)
            assert total.tool_calls == 3
            if legacy:
                assert COUNTERS.isdisjoint(result.run_usage)
                assert all(getattr(total, key) is None for key in COUNTERS)
            else:
                assert total.tool_invocations == 3 and total.tool_failures == 0

    asyncio.run(scenario())


def test_iter_many_keeps_completion_order_while_consumer_pauses():
    async def scenario():
        order = [0, 7, 2, 6, 3, 1, 5, 4]
        ready = asyncio.Event()
        start = [asyncio.Event() for _ in order]
        done = [asyncio.Event() for _ in order]
        started = []

        class GatedAgent(m.Agent):
            async def run(self, text, **kwargs):
                index = int(text)
                started.append(index)
                if len(started) == len(order):
                    ready.set()
                await start[index].wait()
                result = await super().run(text, **kwargs)
                done[index].set()
                return result

        model = ScriptedModel(*(["ok"] * len(order)))
        agent = GatedAgent.create(instructions="Answer.", model=model)
        inputs = (str(i) for i in range(len(order)))
        results = agent.iter_many(inputs, max_concurrency=len(order))
        first = asyncio.create_task(anext(results))
        await asyncio.wait_for(ready.wait(), 5)
        start[0].set()
        received = [(await first)[0]]
        for index in order[1:]:
            start[index].set()
            await asyncio.wait_for(done[index].wait(), 5)
        received.extend([index async for index, _ in results])
        assert received == order

    asyncio.run(scenario())
