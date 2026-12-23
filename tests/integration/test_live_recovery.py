"""Abrupt worker exit on both sides of an approved external write."""

import asyncio
import os
import sys
from contextlib import closing
from uuid import uuid4

import pytest

import moduagent as m
from moduagent.testing import ScriptedModel

URL = os.getenv("REDIS_URL")
pytestmark = pytest.mark.skipif(not URL, reason="REDIS_URL is not configured")


def client():
    from redis.asyncio import Redis

    return Redis.from_url(URL, decode_responses=True, socket_timeout=10)


async def worker(prefix, database, phase):
    async with client() as redis:

        class Reviews(m.SQLiteApprovalStore):
            async def activate(self, approval_id):
                if phase == "pause":
                    await redis.set(prefix + "approval", approval_id, ex=120)
                    await redis.rpush(prefix + "ready", phase)
                    await asyncio.Event().wait()
                await super().activate(approval_id)

        @m.tool(side_effect_level="write")
        async def record(context: m.ToolExecutionContext) -> str:
            """Append one test ticket and simulate a missing response."""
            await redis.rpush(prefix + "writes", context.idempotency_key)
            if phase == "interrupt":
                await redis.rpush(prefix + "ready", phase)
                await asyncio.Event().wait()
            return "saved"

        if phase == "pause":
            model = ScriptedModel(m.ToolCall("call", "record"))
        elif phase == "finish":
            model = ScriptedModel("done")
        else:
            model = ScriptedModel()

        with closing(Reviews(database)) as reviews:
            checkpoints = m.RedisCheckpointStore(
                redis,
                key_prefix=prefix + "runs:",
                ttl_seconds=120,
                lease_ttl_seconds=2,
                serialize_sessions=True,
            )
            history = m.RedisConversationStore(redis, key_prefix=prefix + "history:")
            agent = m.Agent.create(
                model=model,
                instructions="Record.",
                tools=[record],
                conversation_store=history,
                checkpoint_store=checkpoints,
                execution_policy=m.ExecutionPolicy(
                    "review", "1", approval=m.ApprovalPolicy(reviews)
                ),
            )
            if phase == "pause":
                await agent.run("Q", session_id="s")
                raise AssertionError("expected to block before activation")

            ticket = await redis.get(prefix + "approval")
            run_id = (await reviews.get(ticket)).run_id
            view = await agent.get_run_status(run_id, session_id="s")
            assert model.calls == 0
            if phase == "reconcile":
                assert view.requires_reconciliation and not view.can_resume
                writes = await redis.lrange(prefix + "writes", 0, -1)
                assert len(writes) == 1 and view.reconciliation_keys == tuple(writes)
                before = await checkpoints.peek_snapshot(run_id)
                blocked = await agent.resume(run_id, session_id="s")
                assert blocked.error_summary["code"] == "checkpoint_resume_blocked"
                assert before == await checkpoints.peek_snapshot(run_id)
                assert not await history.load("s")
                model.assert_exhausted()
                return

            assert view.can_resume and view.approval_status == "preparing"
            paused = await agent.resume(run_id, session_id="s")
            assert paused.approval_id == ticket and model.calls == 0
            assert not await redis.exists(prefix + "writes")
            await reviews.decide(ticket, approved=True, reviewer="test")
            result = await agent.resume(run_id, session_id="s")
            assert phase == "finish" and result.unwrap() == "done"
            assert [item.content for item in await history.load("s")] == ["Q", "done"]
            assert await checkpoints.peek_snapshot(run_id) is None
            model.assert_exhausted()


@pytest.mark.parametrize("interrupt", [False, True])
def test_restart_at_approval_and_at_external_write(tmp_path, interrupt):
    async def scenario():
        prefix = "moduagent:crash:" + uuid4().hex + ":"
        database = str(tmp_path / "review.db")
        async with client() as redis:

            async def launch(phase, *, stop=False):
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, __file__, prefix, database, phase
                )
                try:
                    if stop:
                        item = await redis.blpop(prefix + "ready", timeout=8)
                        assert item and item[1] == phase
                        proc.kill()
                        assert await asyncio.wait_for(proc.wait(), 5) != 0
                        # Both run and session leases have a two-second TTL.
                        await asyncio.sleep(2.3)
                    else:
                        assert await asyncio.wait_for(proc.wait(), 12) == 0
                finally:
                    if proc.returncode is None:
                        proc.kill()
                        await proc.wait()

            try:
                await launch("pause", stop=True)
                if interrupt:
                    await launch("interrupt", stop=True)
                    await launch("reconcile")
                else:
                    await launch("finish")
                assert await redis.llen(prefix + "writes") == 1
            finally:
                keys = [key async for key in redis.scan_iter(match=prefix + "*")]
                if keys:
                    await redis.delete(*keys)

    asyncio.run(scenario())


if __name__ == "__main__":
    asyncio.run(worker(*sys.argv[1:]))
