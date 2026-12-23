"""Produce a paused run with a previous install and consume it after upgrade."""

import argparse
import asyncio
from contextlib import closing
from pathlib import Path

import moduagent as m
from moduagent.testing import ScriptedModel, ScriptedTool


async def exercise(directory: Path, *, prepare: bool) -> None:
    print("Preparing" if prepare else "Resuming", m.__version__)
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
