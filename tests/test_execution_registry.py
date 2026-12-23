"""Exercise registration through the public entry point and the offline example."""

from __future__ import annotations

import asyncio
import runpy
from pathlib import Path

import pytest

from moduagent import (
    Agent,
    EventType,
    ExecutionRegistry,
    InMemoryCheckpointStore,
    StandardExecutionProfile,
)
from moduagent.errors import ConfigurationError


@pytest.fixture(scope="module")
def example():
    path = Path(__file__).resolve().parents[1] / "examples" / "registered_execution.py"
    return runpy.run_path(str(path))


def _agent(example, registry, execution="word-count", **options):
    return Agent.create(
        model=example["OfflineModel"](),
        instructions="Count words.",
        execution=execution,
        execution_registry=registry,
        **options,
    )


def test_registered_engine_has_local_scope_and_fresh_instances(example) -> None:
    registry = ExecutionRegistry()
    registry.register("word-count", example["WordCountEngine"])
    first = _agent(example, registry)
    second = _agent(example, registry)
    assert first.runtime.engine is not second.runtime.engine
    assert first.inspect().agent_fingerprint == second.inspect().agent_fingerprint
    assert first.inspect().execution_profile.kind == "custom"
    assert first.inspect().execution_profile.engine_id == "word-count"

    with pytest.raises(ValueError, match="unknown execution"):
        _agent(example, ExecutionRegistry())
    with pytest.raises(ValueError, match="execution"):
        _agent(example, None)

    async def scenario() -> None:
        assert await example["build_agent"]().ask("one two three") == "3"
        events = [e async for e in first.stream_all("one two", session_id="s")]
        assert {e.engine_id for e in events} == {"word-count"}
        assert [e.type for e in events].count(EventType.RUN_COMPLETED) == 1
        assert events[-1].data["result"].output == "2"
        assert await second.ask("one") == "1"

    asyncio.run(scenario())


def test_builtin_execution_and_explicit_profiles_skip_factories(example) -> None:
    def unused():
        pytest.fail("unexpected custom engine construction")

    registry = ExecutionRegistry()
    registry.register("unused", unused)
    for mode in ("standard", "plan", StandardExecutionProfile()):
        agent = _agent(example, registry, mode)
        expected = "plan" if mode == "plan" else "standard"
        assert agent.inspect().execution_profile.kind == expected


def test_registry_rejects_ambiguous_registration(example) -> None:
    factory = example["WordCountEngine"]
    registry = ExecutionRegistry()
    for name in ("standard", "plan", "", " word-count"):
        with pytest.raises(ValueError):
            registry.register(name, factory)
    with pytest.raises(TypeError, match="callable"):
        registry.register("word-count", factory())
    registry.register("word-count", factory)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("word-count", lambda: None)
    assert isinstance(registry.create("word-count"), factory)


def test_registry_rejects_invalid_factories_before_running(example) -> None:
    registry = ExecutionRegistry()
    registry.register("missing", lambda: None)
    registry.register("mismatch", example["WordCountEngine"])
    with pytest.raises(TypeError, match="ExecutionEngine"):
        _agent(example, registry, "missing")
    with pytest.raises(ValueError, match="different engine_id"):
        _agent(example, registry, "mismatch")

    class InvalidVersion(example["WordCountEngine"]):
        state_version = 2

    registry.register("word-count", InvalidVersion)
    with pytest.raises(ConfigurationError, match="state_codec version"):
        _agent(example, registry)


def test_registered_engine_resumes_only_with_matching_configuration(example) -> None:
    class Interruptible(example["WordCountEngine"]):
        def __init__(self, mode, interrupt=False):
            self.configuration = {"mode": mode}
            self.interrupt = interrupt

        async def initialize(self, context, services):
            assert self.interrupt, "resume must decode the saved count"
            return await super().initialize(context, services)

        async def execute(self, context, state, services):
            if self.interrupt:
                raise ConnectionError("interrupted")
            async for item in super().execute(context, state, services):
                yield item

    store = InMemoryCheckpointStore()

    def create(mode, interrupt=False):
        registry = ExecutionRegistry()
        registry.register("word-count", lambda: Interruptible(mode, interrupt))
        return _agent(example, registry, checkpoint_store=store)

    async def scenario() -> None:
        failed = await create("words", True).run("one two", session_id="s")
        checkpoint = await store.load_snapshot(failed.run_id)
        assert checkpoint.engine.state == {"count": 2}
        mismatch = await create("other").resume(failed.run_id, session_id="s")
        assert mismatch.error_summary["category"] == "state_migration"
        restored = await create("words").resume(failed.run_id, session_id="s")
        assert restored.output == "2"

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["initialize", "execute", "after_outcome"])
def test_deadline_cancels_engine_and_releases_session(example, phase):
    from moduagent import FinishReason, RunLimits

    async def scenario():
        stopped = asyncio.Event()

        class Stuck(example["WordCountEngine"]):
            async def stall(self):
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()

            async def initialize(self, context, services):
                if phase == "initialize" and not stopped.is_set():
                    await self.stall()
                return await super().initialize(context, services)

            async def execute(self, context, state, services):
                if phase == "execute" and not stopped.is_set():
                    await self.stall()
                async for item in super().execute(context, state, services):
                    yield item
                if phase == "after_outcome" and not stopped.is_set():
                    await self.stall()

        registry = ExecutionRegistry()
        registry.register("word-count", Stuck)
        agent = _agent(example, registry, limits=RunLimits(timeout_seconds=0.1))
        first = await asyncio.wait_for(agent.run("one", session_id="s"), 1)
        assert stopped.is_set()
        assert first.finish_reason is FinishReason.TIMEOUT
        assert first.error_summary["code"] == "run_timeout"
        assert await agent.ask("one two", session_id="s") == "2"

    asyncio.run(scenario())


def test_engine_url_is_normalized_identically_at_composition_and_execution(example):
    class Routed(example["WordCountEngine"]):
        def __init__(self):
            self.configuration = {
                "route": "https://demo@node.example.invalid/job?mode=normal",
            }

    registry = ExecutionRegistry()
    registry.register("word-count", Routed)
    agent = _agent(example, registry)
    assert "demo@" not in str(agent.inspect().to_dict())
    assert asyncio.run(agent.ask("one two")) == "2"
    agent.engine.configuration["route"] = "https://node.example.invalid/changed"
    with pytest.raises(ConfigurationError, match="configuration changed"):
        asyncio.run(agent.ask("one"))


def test_deadline_stops_engine_while_stream_consumer_is_paused(example):
    from moduagent import FinishReason, RunLimits
    from moduagent.runtime.events import AgentEvent

    async def scenario():
        stopped = asyncio.Event()

        class Paused(example["WordCountEngine"]):
            async def execute(self, context, state, services):
                try:
                    await services.defer_event(
                        context,
                        AgentEvent(
                            EventType.MODEL_DELTA,
                            context.run.run_id,
                            {"delta": "first"},
                        ),
                    )
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
                async for item in super().execute(context, state, services):
                    yield item

        registry = ExecutionRegistry()
        registry.register("word-count", Paused)
        agent = _agent(example, registry, limits=RunLimits(timeout_seconds=0.15))
        stream = agent.stream("one", session_id="s")
        event = await asyncio.wait_for(anext(stream), timeout=1)
        assert event.type is EventType.MODEL_DELTA
        await asyncio.wait_for(stopped.wait(), timeout=1)
        remaining = [event async for event in stream]
        assert [event.type for event in remaining] == [EventType.RUN_FAILED]
        assert remaining[0].data["result"].finish_reason is FinishReason.TIMEOUT

    asyncio.run(scenario())


def test_custom_engine_cannot_silently_bypass_result_checks(example):
    from moduagent import ResultValidator

    registry = ExecutionRegistry()
    registry.register("word-count", example["WordCountEngine"])
    with pytest.raises(ConfigurationError, match="Standard or Plan"):
        _agent(
            example,
            registry,
            validators=[ResultValidator("rule", "1", lambda value, ctx: True)],
        )
