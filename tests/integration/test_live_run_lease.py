"""Exercise independent interpreters and the real Redis Lua/expiry semantics."""

from __future__ import annotations

import asyncio
import os
import sys
from uuid import uuid4

import pytest

from moduagent import (
    Agent,
    Message,
    ModelCapabilities,
    ModelResponse,
    RedisCheckpointStore,
    RedisConversationStore,
    ToolCall,
    tool,
)
from moduagent.errors import RunLeaseLostError
from moduagent.persistence import RunCheckpoint
from moduagent.persistence._lease import lease_key
from moduagent.persistence.conversation import append_with_lease

REDIS_URL = os.getenv("REDIS_URL")
pytestmark = pytest.mark.skipif(not REDIS_URL, reason="REDIS_URL is not configured")


def client():
    from redis.asyncio import Redis

    return Redis.from_url(
        REDIS_URL, decode_responses=True, socket_connect_timeout=3, socket_timeout=5
    )


class Model:
    capabilities = ModelCapabilities(streaming=False)

    def __init__(self, offline):
        self.offline = offline
        self.calls = 0

    async def complete(self, request):
        if self.offline:
            self.offline = False
            raise ConnectionError("initial failure")
        self.calls += 1
        if self.calls == 1:
            call = ToolCall("1", "record", {})
            return ModelResponse(
                Message.assistant(None, (call,)), finish_reason="tool_calls"
            )
        return ModelResponse(Message.assistant("ok"), finish_reason="stop")


async def worker(prefix: str, first: bool):
    async with client() as redis:

        @tool
        async def record() -> str:
            """Record one simulated ticket in the test namespace."""
            count = await redis.incr(prefix + "tickets")
            if count == 1:
                await redis.rpush(prefix + "started", "ready")
                for _ in range(100):
                    if await redis.get(prefix + "finish"):
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise TimeoutError("parent did not unblock tool")
            return "saved"

        model = Model(offline=first)
        agent = Agent.create(
            instructions="Record a ticket.",
            model=model,
            tools=[record],
            conversation_store=RedisConversationStore(
                redis, key_prefix=prefix + "history:"
            ),
            checkpoint_store=RedisCheckpointStore(
                redis,
                key_prefix=prefix + "runs:",
                ttl_seconds=60,
                lease_ttl_seconds=1,
            ),
        )
        if first:
            failed = await agent.run("Q", session_id="s")
            assert failed.recovery_action == "RESUME", failed.error_summary
            await redis.set(prefix + "run", failed.run_id, ex=60)
        run_id = await redis.get(prefix + "run")
        result = await agent.resume(run_id, session_id="s")
        if first:
            assert result.unwrap() == "ok"
        else:
            assert result.error_summary["code"] == "run_in_progress"
            assert model.calls == 0


async def spawn(prefix, role):
    return await asyncio.create_subprocess_exec(sys.executable, __file__, prefix, role)


def test_two_python_processes_share_one_renewed_lease():
    async def scenario():
        prefix = f"moduagent:test:{uuid4().hex}:"
        async with client() as redis:
            owner = await spawn(prefix, "first")
            processes = [owner]
            try:
                assert await redis.blpop(prefix + "started", timeout=4)
                run_id = await redis.get(prefix + "run")
                key = lease_key(prefix + "runs:", run_id)
                token = await redis.get(key)
                assert token and await redis.ttl(key) >= 0
                assert await redis.ttl(prefix + "runs:v5:" + run_id) > 1
                await asyncio.sleep(1.3)
                assert await redis.get(key) == token
                contender = await spawn(prefix, "second")
                processes.append(contender)
                assert await asyncio.wait_for(contender.wait(), 5) == 0
                assert await redis.get(key) == token
                await redis.set(prefix + "finish", "yes", ex=60)
                assert await asyncio.wait_for(owner.wait(), 5) == 0
                assert await redis.get(prefix + "tickets") == "1"
                assert not await redis.exists(key, prefix + "runs:v5:" + run_id)
                history = RedisConversationStore(redis, key_prefix=prefix + "history:")
                assert [m.content for m in await history.load("s")] == ["Q", "ok"]
            finally:
                for process in processes:
                    if process.returncode is None:
                        process.kill()
                        await process.wait()
                keys = [k async for k in redis.scan_iter(match=prefix + "*")]
                if keys:
                    await redis.delete(*keys)

    asyncio.run(scenario())


def test_expired_worker_cannot_write_delete_append_or_unlock_successor():
    async def scenario():
        prefix = f"moduagent:test:{uuid4().hex}:"
        async with client() as redis:
            store = RedisCheckpointStore(
                redis, key_prefix=prefix + "runs:", lease_ttl_seconds=1
            )
            history = RedisConversationStore(redis, key_prefix=prefix + "history:")
            run_id = uuid4().hex
            old = store._for_run(run_id)
            new = store._for_run(run_id)
            loop = asyncio.get_running_loop()
            # Stop renewals, leaving the token to expire on the server.
            await old._run_lease.acquire(loop.time())
            key = old._run_lease.key
            try:
                await asyncio.sleep(1.2)
                assert not await redis.exists(key)
                await new._run_lease.acquire(loop.time() + 10)
                token = await redis.get(key)
                fresh = RunCheckpoint(
                    run_id=run_id, session_id="s", messages=(), input="fresh"
                )
                await new.save(fresh)
                with pytest.raises(RunLeaseLostError):
                    stale = RunCheckpoint(
                        run_id=run_id, session_id="s", messages=(), input="old"
                    )
                    await old.save(stale)
                with pytest.raises(RunLeaseLostError):
                    await old.delete(run_id)
                await old._run_lease.close()
                assert await redis.get(key) == token
                assert (await new.load(run_id)).input == "fresh"
                assert await append_with_lease(
                    history, new._run_lease, "s", "batch", (Message.user("fresh"),)
                )
                await redis.set(key, "replacement", ex=2)
                with pytest.raises(RunLeaseLostError):
                    await append_with_lease(
                        history, new._run_lease, "s", "other", (Message.user("old"),)
                    )
                assert [m.content for m in await history.load("s")] == ["fresh"]
            finally:
                await old._run_lease.close()
                await new._run_lease.close()
                await redis.delete(key)
                await store.delete(run_id)
                await history.clear("s")

    asyncio.run(scenario())


def test_session_lease_rejects_a_different_run_and_fences_stale_history():
    async def scenario():
        prefix = "sessions-" + uuid4().hex + ":"
        async with client() as redis:
            history = RedisConversationStore(redis, key_prefix=prefix, ttl_seconds=60)

            def worker(model):
                return Agent.create(
                    model=model,
                    instructions="Answer.",
                    conversation_store=history,
                    checkpoint_store=RedisCheckpointStore(
                        redis,
                        key_prefix=prefix,
                        ttl_seconds=60,
                        lease_ttl_seconds=3,
                        serialize_sessions=True,
                    ),
                )

            owner = worker(Model(False)).stream_all("first", session_id="s")
            first = await anext(owner)
            key = lease_key(prefix, "s", scope="session")
            try:
                other = Model(False)
                busy = await worker(other).run("second", session_id="s")
                assert busy.error_summary["code"] == "session_in_progress"
                assert busy.recovery_action == "RETRY"
                assert other.calls == 0
                assert await redis.get(key)
                assert not await history.load("s")
                assert not await redis.exists(lease_key(prefix, busy.run_id))
            finally:
                await owner.aclose()
            assert not await redis.exists(key, lease_key(prefix, first.run_id))
            store = worker(Model(False)).runtime.checkpoint_store
            bound = store._for_run("third", "s")
            lease = bound._run_lease
            await lease.acquire(asyncio.get_running_loop().time() + 10)
            prior = await history.load("s")
            try:
                await redis.set(key, "replacement", ex=3)
                with pytest.raises(RunLeaseLostError):
                    await append_with_lease(
                        history, lease, "s", "batch", (Message.user("stale"),)
                    )
                with pytest.raises(RunLeaseLostError):
                    await bound.delete("third")
            finally:
                await lease.close()
            assert await redis.get(key) == "replacement"
            assert await history.load("s") == prior
            await redis.delete(key)

    asyncio.run(scenario())


def test_approved_batch_survives_redis_checkpoint_reload(tmp_path):
    from moduagent import ApprovalPolicy, ExecutionPolicy, SQLiteApprovalStore

    async def scenario():
        prefix = f"approval:{uuid4().hex}:"
        async with client() as redis:
            model = Model(False)

            @tool
            async def record() -> str:
                """Record an approved test ticket."""
                await redis.incr(prefix + "tickets")
                return "saved"

            def build(db):
                return Agent.create(
                    instructions="Record.",
                    model=model,
                    tools=[record],
                    execution_policy=ExecutionPolicy(
                        "review", "1", approval=ApprovalPolicy(db)
                    ),
                    conversation_store=RedisConversationStore(
                        redis, key_prefix=prefix + "history:"
                    ),
                    checkpoint_store=RedisCheckpointStore(
                        redis,
                        key_prefix=prefix + "runs:",
                        ttl_seconds=60,
                        lease_ttl_seconds=3,
                        serialize_sessions=True,
                    ),
                )

            path = tmp_path / "approval.db"
            db = SQLiteApprovalStore(path)
            try:
                first = await build(db).run("Q", session_id="s")
                assert first.approval_id
                assert not await redis.exists(prefix + "tickets")
                db.close()
                db = SQLiteApprovalStore(path)
                await db.decide(first.approval_id, approved=True, reviewer="alice")
                result = await build(db).resume(first.run_id, session_id="s")
                assert result.unwrap() == "ok"
                assert await redis.get(prefix + "tickets") == "1"
                assert model.calls == 2
            finally:
                db.close()
                keys = [k async for k in redis.scan_iter(match=prefix + "*")]
                if keys:
                    await redis.delete(*keys)

    asyncio.run(scenario())


if __name__ == "__main__":
    asyncio.run(worker(sys.argv[1], sys.argv[2] == "first"))
