"""Produce a paused run with a previous install and consume it after upgrade."""

import argparse
import asyncio
import json
from contextlib import closing
from pathlib import Path

import moduagent as m
from moduagent.testing import ScriptedModel, ScriptedTool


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
    assert save.calls == model.calls == 0
    assert await store.load_snapshot(snapshot.run_id) == snapshot


async def exercise(directory: Path, *, prepare: bool) -> None:
    print("Preparing" if prepare else "Resuming", m.__version__)
    await interrupted_plan(directory, prepare)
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
