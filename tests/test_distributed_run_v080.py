"""Deterministic ownership interleavings. CI also executes the scripts on Redis."""

import asyncio

import pytest

from moduagent import (
    Agent,
    InMemoryConversationStore,
    Message,
    ModelCapabilities,
    ModelResponse,
    RedisCheckpointStore,
    RetryConfig,
    ToolCall,
    ToolExecutionContext,
    tool,
)
from moduagent.errors import RunInProgressError, RunLeaseLostError
from moduagent.persistence._lease import _ACQUIRE, _MUTATE, _RELEASE, _RENEW, lease_key


class Redis:
    """Script-result double with deterministic lease loss and no wall clock."""

    def __init__(self):
        self.data = {}
        self.unavailable = False

    async def get(self, key):
        return self.data.get(key)

    async def set(self, key, value):
        raise AssertionError("unguarded write")

    async def delete(self, key):
        raise AssertionError("unguarded delete")

    async def eval(self, script, n, *values):
        if self.unavailable:
            raise ConnectionError("private connection string")
        key, *keys = values[:n]
        token, *args = values[n:]
        owner = self.data.get(key)
        if script == _ACQUIRE:
            if owner:
                return 0
            self.data[key] = token
            return 1
        if (owner or "") != token:
            return 0
        if script == _RELEASE:
            del self.data[key]
        elif script == _MUTATE:
            operation, _, payload = args
            if operation == "delete":
                for item in keys:
                    self.data.pop(item, None)
            else:
                self.data[keys[0]] = payload
        else:
            assert script == _RENEW
        return 1


class Model:
    capabilities = ModelCapabilities(streaming=False)

    def __init__(self, *items):
        self.items = iter(items)
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        item = next(self.items)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, ToolCall):
            return ModelResponse(
                Message.assistant(None, (item,)), finish_reason="tool_calls"
            )
        if callable(item):
            item = await item()
        return ModelResponse(Message.assistant(item), finish_reason="stop")


def build(redis, model, history, **options):
    return Agent.create(
        model=model,
        instructions="Record one ticket.",
        checkpoint_store=RedisCheckpointStore(
            redis, key_prefix="test:", lease_ttl_seconds=1
        ),
        conversation_store=history,
        **options,
    )


def test_two_redis_adapters_cannot_both_issue_the_same_write():
    async def scenario():
        redis = Redis()
        history = InMemoryConversationStore()
        entered = asyncio.Event()
        finish = asyncio.Event()
        effects = []

        @tool
        async def record() -> str:
            """Record a ticket."""
            effects.append(1)
            entered.set()
            await finish.wait()
            return "saved"

        def worker(model):
            return build(redis, model, history, tools=[record])

        first = await worker(Model(ConnectionError())).run("Q", session_id="s")
        call = ToolCall("1", "record", {})
        owner = asyncio.create_task(
            worker(Model(call, "ok")).resume(first.run_id, session_id="s")
        )
        key = lease_key("test:", first.run_id)
        try:
            await asyncio.wait_for(entered.wait(), 2)
            previous = redis.data.copy()
            model = Model(call, "ok")
            rejected = await worker(model).resume(first.run_id, session_id="s")
            assert rejected.error_summary["code"] == "run_in_progress"
            assert rejected.recovery_action == "RECONCILE"
            assert not rejected.error_summary["retryable"]
            assert model.calls == 0
            assert redis.data == previous
            assert previous[key] not in repr(rejected)
            assert previous[key] not in previous["test:v5:" + first.run_id]
        finally:
            finish.set()
            result = await owner
        assert result.unwrap() == "ok"
        assert effects == [1]
        assert not redis.data
        assert [m.content for m in await history.load("s")] == ["Q", "ok"]

    asyncio.run(scenario())


def test_redis_unavailable_fails_closed_without_model_or_history():
    redis = Redis()
    redis.unavailable = True
    history = InMemoryConversationStore()
    model = Model("wrong")
    result = asyncio.run(build(redis, model, history).run("Q", session_id="s"))
    assert result.error_summary["code"] == "run_lease_unavailable"
    assert result.recovery_action == "STOP"
    assert model.calls == 0 and not redis.data
    assert "private" not in repr(result)


def test_heartbeat_loss_cancels_inflight_model_and_preserves_new_owner():
    async def scenario():
        redis = Redis()
        history = InMemoryConversationStore()
        entered = asyncio.Event()
        cancelled = asyncio.Event()

        async def block():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        agent = build(redis, Model(block), history)
        task = asyncio.create_task(agent.run("Q", session_id="s"))
        await asyncio.wait_for(entered.wait(), 2)
        key = next(k for k in redis.data if k.startswith("moduagent:run-lease:"))
        redis.data[key] = "replacement"
        original = redis.data.copy()
        result = await asyncio.wait_for(task, 3)
        assert cancelled.is_set()
        assert result.error_summary["code"] == "run_lease_lost"
        assert not result.error_summary["resumable"]
        assert result.recovery_action == "RECONCILE"
        assert result.output is None
        assert redis.data == original
        assert not await history.load("s")

    asyncio.run(scenario())


def test_cancelled_owner_and_closed_stream_release_redis():
    async def scenario():
        redis = Redis()
        entered = asyncio.Event()

        async def block():
            entered.set()
            await asyncio.Event().wait()

        agent = build(redis, Model(block), InMemoryConversationStore())
        task = asyncio.create_task(agent.run("Q", session_id="s"))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not any(k.startswith("moduagent:run-lease:") for k in redis.data)
        stream = agent.stream_all("Q", session_id="s")
        started = await anext(stream)
        key = lease_key("test:", started.run_id)
        assert key in redis.data
        await stream.aclose()
        assert key not in redis.data

    asyncio.run(scenario())


def test_stale_or_unbound_writers_cannot_delete_the_active_snapshot():
    async def scenario():
        redis = Redis()
        history = InMemoryConversationStore()
        agent = build(redis, Model(ConnectionError()), history)
        failed = await agent.run("Q", session_id="s")
        store = agent.runtime.checkpoint_store
        run_id = failed.run_id
        snapshot = await store.load_snapshot(run_id)
        active = store._for_run(run_id)
        lease = active._run_lease
        await lease.acquire(asyncio.get_running_loop().time() + 5)
        with pytest.raises(RunInProgressError):
            await store.delete(run_id)
        with pytest.raises(RunInProgressError):
            await store.save_snapshot(snapshot)
        redis.data[lease.key] = "replacement"
        expected = redis.data.copy()
        with pytest.raises(RunLeaseLostError):
            await active.delete(run_id)
        with pytest.raises(RunLeaseLostError):
            await active.save_snapshot(snapshot)
        await lease.close()
        assert redis.data == expected

    asyncio.run(scenario())


@pytest.mark.parametrize("lose", [True, False])
def test_retries_check_ownership_and_keep_one_key_per_logical_call(lose):
    async def scenario():
        redis = Redis()
        keys = []

        @tool(idempotent=True, side_effect_level="write")
        async def record(context: ToolExecutionContext) -> str:
            """Record a ticket using the supplied idempotency key."""
            keys.append(context.idempotency_key)
            if len(keys) == 1:
                if lose:
                    redis.data[lease_key("test:", context.run_id)] = "replacement"
                raise RuntimeError("temporary")
            return "ok"

        call = ToolCall("same", "record", {})
        agent = build(
            redis,
            Model(call, call, "ok"),
            InMemoryConversationStore(),
            tools=[record],
            retry=RetryConfig(max_attempts=2, initial_delay=0, max_delay=0),
        )
        result = await agent.run("Q", session_id="s")
        assert keys[0] and len(keys[0]) == 64
        if lose:
            assert result.error_summary["code"] == "run_lease_lost"
            assert len(keys) == 1
        else:
            assert result.unwrap() == "ok"
            assert len(keys) == 3
            assert keys[0] == keys[1] != keys[2]

    asyncio.run(scenario())


@pytest.mark.parametrize("ttl", [0, -1, True, 0.5])
def test_invalid_lease_ttl_rejected(ttl):
    with pytest.raises(ValueError, match="lease_ttl_seconds"):
        RedisCheckpointStore(Redis(), lease_ttl_seconds=ttl)


def test_missing_eval_rejected_at_setup():
    redis = Redis()
    redis.eval = None
    with pytest.raises(TypeError, match="eval"):
        RedisCheckpointStore(redis, lease_ttl_seconds=5)


def test_bound_checkpoint_cannot_be_resumed_by_an_unleased_agent():
    async def scenario():
        redis = Redis()
        history = InMemoryConversationStore()
        agent = build(redis, Model(ConnectionError()), history)
        assert agent.inspect().persistence_policy["lease_ttl_seconds"] == 1
        failed = await agent.run("Q", session_id="s")
        model = Model("wrong")
        unchecked = Agent.create(
            model=model,
            instructions="Record one ticket.",
            checkpoint_store=RedisCheckpointStore(redis, key_prefix="test:"),
            conversation_store=history,
        )
        before = redis.data.copy()
        rejected = await unchecked.resume(failed.run_id, session_id="s")
        assert not rejected.error_summary["resumable"]
        assert model.calls == 0
        assert redis.data == before

    asyncio.run(scenario())
