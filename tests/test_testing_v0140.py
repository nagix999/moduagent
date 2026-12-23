import asyncio
import json
from contextlib import closing
from dataclasses import replace

import pytest
from pydantic import BaseModel

import moduagent as m
from moduagent.cli import main
from moduagent.testing import (
    EventRecorder,
    RunReport,
    ScriptedModel,
    ScriptedTool,
    preflight,
)


class Args(BaseModel):
    value: str


def test_scripted_review_resume_and_reports():
    async def scenario():
        recorder = EventRecorder()
        tool = ScriptedTool(
            "save", "private-data", input_model=Args, side_effect_level="write"
        )
        model = ScriptedModel(
            m.ToolCall("one", "save", {"value": "private-arg"}), "private-output"
        )
        with closing(m.InMemoryApprovalStore()) as db:
            agent = m.Agent.create(
                model=model,
                instructions="private-instructions",
                tools=[tool],
                event_sink=recorder,
                checkpoint_store=m.InMemoryCheckpointStore(),
                execution_policy=m.ExecutionPolicy(
                    "review", "1", approval=m.ApprovalPolicy(db)
                ),
            )
            assert not preflight(agent)
            assert model.calls == tool.calls == 0
            first = await agent.run("private-input", session_id="s")
            assert first.approval_id and model.calls == 1 and tool.calls == 0
            await db.decide(first.approval_id, approved=True, reviewer="alice")
            result = await agent.resume(first.run_id, session_id="s")
            assert result.unwrap() == "private-output"
            model.assert_exhausted()
            tool.assert_exhausted()
            recorder.assert_count(m.EventType.TOOL_STARTED, 1)
            recorder.assert_order(
                m.EventType.RUN_PAUSED,
                m.EventType.TOOL_STARTED,
                m.EventType.RUN_COMPLETED,
            )
            report = RunReport.from_result(result, check_passed=True)
            report.assert_within(model_turns=2, tool_calls=1)
            assert report.tool_order == ("save",)
            assert "private-" not in report.to_json() + repr(recorder.events)
            assert RunReport.from_json(report.to_json()) == report
            with pytest.raises(AssertionError):
                report.assert_within(model_turns=1, tool_calls=1)

    asyncio.run(scenario())


def test_dry_checks_do_not_execute_callbacks():
    model = ScriptedModel("answer")
    tool = ScriptedTool("write", "saved", side_effect_level="write")
    agent = m.Agent.create(
        model=model,
        instructions="Check.",
        tools=[tool],
        requirements=[m.ToolCalledExactlyOnce("write")],
        limits=m.RunLimits(max_model_turns=1),
    )
    codes = {finding.code for finding in preflight(agent)}
    assert {"unreviewed_write", "turn_budget"} <= codes
    assert model.calls == tool.calls == 0


def test_streaming_and_exhaustion():
    async def scenario():
        model = ScriptedModel("hello", chunk_size=2)
        agent = m.Agent.create(model=model, instructions="Reply.")
        with pytest.raises(AssertionError):
            model.assert_exhausted()
        assert "".join([s async for s in agent.stream_text("Q")]) == "hello"
        model.assert_exhausted()
        assert (await agent.run("again")).error_summary
        with pytest.raises(AssertionError):
            model.assert_exhausted()

    asyncio.run(scenario())


def test_scripted_failure_and_cancellation():
    async def scenario():
        called = asyncio.Event()
        closed = asyncio.Event()

        async def block(request):
            called.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        model = ScriptedModel(RuntimeError("private-failure"), block)
        agent = m.Agent.create(model=model, instructions="Check.")
        result = await agent.run("fail")
        assert result.error_summary
        assert "private" not in RunReport.from_result(result).to_json()
        task = asyncio.create_task(agent.run("wait"))
        await asyncio.wait_for(called.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()
        model.assert_exhausted()

    asyncio.run(scenario())


def test_comparison_cli_and_budget(tmp_path, capsys):
    reply = m.ModelResponse(
        m.Message.assistant("ok"), usage={"input_tokens": 9, "output_tokens": 3}
    )
    agent = m.Agent.create(instructions="Help.", model=ScriptedModel(reply))
    report = RunReport.from_result(asyncio.run(agent.run("Q")), check_passed=True)
    assert report.total_tokens == 12 and report.version == m.__version__
    with pytest.raises(AssertionError):
        report.assert_within(model_turns=1, tool_calls=0, total_tokens=11)
    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    args = ["compare", str(before), str(after)]
    before.write_text(report.to_json())
    after.write_text(replace(report, duration_seconds=5).to_json())
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["changed"] == []
    changed = replace(report, check_passed=False, model_turns=2)
    after.write_text(changed.to_json())
    assert main(args) == 1
    diff = json.loads(capsys.readouterr().out)
    assert diff["model_turns_delta"] == 1 and diff["changed"] == ["check_passed"]
    after.write_text("{}")
    assert main(args) == 2
    for key, value in (("tool_calls", -1), ("duration_seconds", float("nan"))):
        with pytest.raises(ValueError):
            replace(report, **{key: value})


def test_rehearse_failure_without_executing_external_code():
    async def scenario():
        tool = ScriptedTool("read", ValueError("private-argument"))
        model = ScriptedModel(m.ToolCall("c", "read", {}), "Could not read")
        recorder = EventRecorder()
        agent = m.Agent.create(
            model=model,
            instructions="Read.",
            tools=[tool],
            event_sink=recorder,
        )
        result = await agent.run("Q")
        tool.assert_exhausted()
        recorder.assert_count(m.EventType.TOOL_COMPLETED, 1)
        report = RunReport.from_result(result, check_passed=False)
        assert "private-argument" not in report.to_json()
        with pytest.raises(AssertionError):
            recorder.assert_count(m.EventType.TOOL_COMPLETED, 0)
        with pytest.raises(AssertionError):
            recorder.assert_order(m.EventType.TOOL_COMPLETED, m.EventType.TOOL_STARTED)
        with pytest.raises(ValueError):
            report.assert_within(model_turns=-1, tool_calls=0)

    asyncio.run(scenario())


def test_check_step_budget_for_a_reviewed_write():
    with closing(m.InMemoryApprovalStore()) as db:
        agent = m.Agent.create(
            model=ScriptedModel(),
            instructions="Write.",
            tools=[ScriptedTool("save", "ok", side_effect_level="write")],
            limits=m.RunLimits(max_steps=1),
            checkpoint_store=m.InMemoryCheckpointStore(),
            execution_policy=m.ExecutionPolicy(
                "review", "1", approval=m.ApprovalPolicy(db)
            ),
        )
        assert {finding.code for finding in preflight(agent)} == {"step_budget"}
