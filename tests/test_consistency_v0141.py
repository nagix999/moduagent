import asyncio
import json
from contextlib import closing

import pytest

import moduagent as m
from moduagent.testing import RunReport, ScriptedModel, ScriptedTool, preflight
from test_execution_policy_v090 import completed, plan
from test_tool_approval_v0100 import Scenario


@pytest.mark.parametrize("steps", [1, 2, 3])
@pytest.mark.parametrize("short", [False, True])
def test_plan_minimum_turns_before_approval(steps, short):
    async def scenario():
        s = Scenario("plan")
        ids = [f"s{i}" for i in range(steps)]
        payload = [json.loads(plan(step))["steps"][0] for step in ids]
        payload[0]["allowed_tools"] = ["record"]
        for i in range(1, steps):
            payload[i]["dependencies"] = [ids[i - 1]]
        tool = ScriptedTool("record", "saved", side_effect_level="write")
        model = ScriptedModel(
            json.dumps({"steps": payload}),
            m.ToolCall("a", "record", {}),
            *(completed(step) for step in ids),
            "done",
        )
        with closing(s.reviews):
            agent = m.Agent.create(
                model=model,
                instructions="Go.",
                execution="plan",
                tools=[tool],
                execution_policy=m.ExecutionPolicy(
                    "test", "1", approval=m.ApprovalPolicy(s.reviews)
                ),
                checkpoint_store=s.checkpoints,
                limits=m.RunLimits(max_model_turns=steps + 3 - short),
            )
            if short and steps == 1:
                assert "turn_budget" in {item.code for item in preflight(agent)}
            first = await agent.run("go", session_id="s")
            if short:
                assert first.error_summary["code"] == "insufficient_completion_budget"
                assert not first.approval_id and not tool.calls
                return
            await s.reviews.decide(first.approval_id, approved=True, reviewer="alice")
            result = await agent.resume(first.run_id, session_id="s")
            assert result.unwrap() == "done" and tool.calls == 1

    asyncio.run(scenario())


def test_failed_pause_withdraws_the_ticket():
    class Capture(m.InMemoryApprovalStore):
        async def submit(self, request):
            self.key = request.approval_id
            await super().submit(request)

    class Fail(m.InMemoryCheckpointStore):
        async def save_snapshot(self, snapshot):
            if snapshot.common_state.status == "waiting_for_approval":
                raise RuntimeError("failed")
            await super().save_snapshot(snapshot)

    async def scenario():
        s = Scenario()
        s.checkpoints = Fail()
        with closing(s.reviews), closing(Capture()) as store:
            result = await s.build(store=store).run("go")
            assert result.error_summary["code"] == "persistence_failed"
            assert (await store.get(store.key)).status == "invalidated"
            with pytest.raises(m.ApprovalError):
                await store.decide(store.key, approved=True, reviewer="alice")
            assert not s.writes

    asyncio.run(scenario())


@pytest.mark.parametrize("fail", [False, True])
def test_stream_preserves_usage_without_private_trace(fail):
    async def scenario():
        agent = m.Agent.create(
            instructions="Use tool.",
            model=ScriptedModel(
                m.ToolCall("a", "save", {}), RuntimeError() if fail else "ok"
            ),
            tools=[ScriptedTool("save", "private")],
        )
        events = [e async for e in agent.stream("go")]
        result = events[-1].data["result"]
        assert not result.tool_trace
        assert RunReport.from_result(result).model_turns == 2
        assert m.BatchUsage.from_results([result]).tool_calls == 1

    asyncio.run(scenario())


def test_detect_failed_tool_and_read_legacy_report():
    async def run(reply):
        agent = m.Agent.create(
            instructions="Save.",
            model=ScriptedModel(m.ToolCall("c", "save", {}), "done"),
            tools=[ScriptedTool("save", reply)],
        )
        return RunReport.from_result(await agent.run("go"))

    good = asyncio.run(run("ok"))
    failed = asyncio.run(run(ValueError("error")))
    assert failed.compare(good).changed == ("tool_success",)
    data = json.loads(good.to_json())
    data.pop("tool_success")
    assert RunReport.from_json(json.dumps(data)).tool_success is None
