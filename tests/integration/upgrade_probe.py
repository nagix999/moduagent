"""Produce a paused run with a previous install and consume it after upgrade."""

import argparse
import asyncio
import json
from contextlib import closing
from pathlib import Path

import moduagent as m
from moduagent.testing import RunReport, ScriptedModel, ScriptedTool


async def interrupted_plan(directory: Path, prepare: bool) -> None:
    path = directory / "interrupted.json"
    store = m.InMemoryCheckpointStore()
    plan = {
        "step_id": "s0",
        "objective": "save",
        "completion_criteria": ["saved"],
        "expected_output": "receipt",
        "dependencies": [],
        "allowed_tools": ["save"],
    }
    model = ScriptedModel(
        json.dumps({"steps": [plan]}),
        m.ToolCall("a", "save"),
        RuntimeError("revision unavailable"),
    )
    save = ScriptedTool("save", TimeoutError(), side_effect_level="write")
    agent = m.Agent.create(
        execution="plan",
        instructions="Save.",
        model=model,
        tools=[save],
        checkpoint_store=store,
    )
    if prepare:
        result = await agent.run("save", session_id="demo")
        assert save.calls == 1 and result.output is None
        snapshot = await store.load_snapshot(result.run_id)
        path.write_text(snapshot.to_json(), encoding="utf-8")
        return
    snapshot = m.RunSnapshot.from_json(path.read_bytes())
    await store.save_snapshot(snapshot)
    view = await agent.get_run_status(snapshot.run_id, session_id="demo")
    assert view.requires_reconciliation and not view.can_resume
    assert len(view.reconciliation_keys) == 1
    blocked = await agent.resume(snapshot.run_id, session_id="demo")
    assert blocked.error_summary["code"] == "checkpoint_resume_blocked"
    assert blocked.recovery_action == "MANUAL_REVIEW"
    assert not blocked.reconciliation_keys
    after = await agent.get_run_status(snapshot.run_id, session_id="demo")
    assert after.requires_reconciliation and not after.can_resume
    assert after.reconciliation_keys == view.reconciliation_keys
    assert save.calls == model.calls == 0
    assert await store.load_snapshot(snapshot.run_id) == snapshot


async def carried_counts(directory: Path, prepare: bool) -> None:
    """Count across a read and a separate reviewed write, without replay."""
    path = directory / "counts.json"
    origin = directory / "source.txt"
    report_path = directory / "report.json"
    store = m.InMemoryCheckpointStore()
    model = (
        ScriptedModel(m.ToolCall("a", "lookup"), m.ToolCall("b", "save"))
        if prepare
        else ScriptedModel("done")
    )
    lookup = ScriptedTool("lookup", "ok", side_effect_level="read")
    save = ScriptedTool("save", "ok", side_effect_level="write")
    with closing(m.SQLiteApprovalStore(directory / "counts.db")) as reviews:
        agent = m.Agent.create(
            instructions="Check and save.",
            model=model,
            tools=[lookup, save],
            checkpoint_store=store,
            execution_policy=m.ExecutionPolicy(
                "review",
                "1",
                approval=m.ApprovalPolicy(reviews, tools=("save",), ttl_seconds=600),
            ),
        )
        if prepare:
            paused = await agent.run("save", session_id="demo")
            assert paused.approval_id and lookup.calls == 1 and save.calls == 0
            snapshot = await store.load_snapshot(paused.run_id)
            path.write_text(snapshot.to_json(), encoding="utf-8")
            origin.write_text(m.__version__, encoding="utf-8")
            report_path.write_text(
                RunReport.from_result(paused).to_json(), encoding="utf-8"
            )
            return

        from moduagent.testing import verify_scenario

        # Read the real previous serializer's output, not a reconstructed fixture.
        raw = report_path.read_text(encoding="utf-8")
        prior = RunReport.from_json(raw)
        assert prior.version == origin.read_text(encoding="utf-8")
        assert prior.finish_reason == "waiting_for_approval"
        assert prior.tool_order == ("lookup",) and prior.tool_calls == 1
        assert prior.tool_invocations == json.loads(raw).get("tool_invocations")
        assert RunReport.from_json(prior.to_json()) == prior

        snapshot = m.RunSnapshot.from_json(path.read_bytes())
        await store.save_snapshot(snapshot)
        status = await agent.get_run_status(snapshot.run_id, session_id="demo")
        await reviews.decide(status.approval_id, approved=True, reviewer="test")
        result = await agent.resume(snapshot.run_id, session_id="demo")
        assert result.unwrap() == "done" and lookup.calls == 0 and save.calls == 1
        assert result.run_usage["tool_calls"] == 2
        report = RunReport.from_result(result)
        complete = origin.read_text(encoding="utf-8") not in {"0.14.0", "0.14.1"}
        assert report.tool_order == ("lookup", "save")
        assert report.tool_invocations == (2 if complete else None)
        assert report.tool_requests == (2 if complete else None)
        assert verify_scenario(report, tool_order=report.tool_order).ok == complete
        for count in range(3):
            check = verify_scenario(report, tool_invocations=count)
            assert check.ok == (complete and count == 2)


async def exercise(directory: Path, *, prepare: bool) -> None:
    print("Preparing" if prepare else "Resuming", m.__version__)
    await interrupted_plan(directory, prepare)
    await carried_counts(directory, prepare)
    snapshot_path = directory / "paused.json"
    model = ScriptedModel(m.ToolCall("1", "save") if prepare else "done")
    save = ScriptedTool("save", "recorded", side_effect_level="write")
    store = m.InMemoryCheckpointStore()
    with closing(m.SQLiteApprovalStore(directory / "reviews.db")) as reviews:
        agent = m.Agent.create(
            instructions="Save.",
            model=model,
            tools=[save],
            checkpoint_store=store,
            execution_policy=m.ExecutionPolicy(
                "review", "1", approval=m.ApprovalPolicy(reviews, ttl_seconds=600)
            ),
        )
        if prepare:
            paused = await agent.run("save", session_id="demo")
            assert paused.approval_id and save.calls == 0
            snap = await store.load_snapshot(paused.run_id)
            with snapshot_path.open("x", encoding="utf-8") as target:
                target.write(snap.to_json())
            model.assert_exhausted()
            return
        snapshot = m.RunSnapshot.from_json(snapshot_path.read_bytes())
        await store.save_snapshot(snapshot)
        run_id = snapshot.run_id
        status = await agent.get_run_status(run_id, session_id="demo")
        assert status.recovery_action == "AWAIT_APPROVAL"
        assert status.approval_id and model.calls == save.calls == 0
        await reviews.decide(status.approval_id, approved=True, reviewer="test")
        result = await agent.resume(run_id, session_id="demo")
        assert result.unwrap() == "done"
        assert model.calls == save.calls == 1
        assert result.run_usage["model_turns"] == 2
        assert await store.load_snapshot(run_id) is None
        model.assert_exhausted()
        save.assert_exhausted()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "resume"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expected")
    args = parser.parse_args()
    if args.expected is not None and m.__version__ != args.expected:
        raise RuntimeError("Unexpected source version")
    asyncio.run(exercise(args.directory, prepare=args.action == "prepare"))
