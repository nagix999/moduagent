import asyncio
import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest

import moduagent as m
from moduagent.testing import (
    ScriptedModel,
    ScriptedTool,
    preflight,
    verify_engine,
    verify_model,
    verify_store,
    verify_tool,
)


def test_settings_are_explicit_and_resolve_identically():
    model = ScriptedModel("answer")
    limits = m.RunLimits(max_steps=3)
    config = m.AgentConfig(
        name="demo", instructions="Check.", limits=limits, model_options={"top_p": 1}
    )
    first = m.Agent.from_config(config, model=model)
    second = m.Agent.create(
        model=model,
        name="demo",
        instructions="Check.",
        limits=limits,
        model_options={"top_p": 1},
    )
    assert first.inspect().agent_fingerprint == second.inspect().agent_fingerprint
    with pytest.raises(TypeError, match="already set"):
        m.Agent.from_config(config, model=model, limits=limits)
    with pytest.raises(TypeError):
        m.Agent.from_config({}, model=model)
    with pytest.raises(TypeError):
        m.Agent.from_config(config, model=model, invalid=True)
    assert asyncio.run(first.ask("Q")) == "answer"


def test_capabilities_do_not_count_as_probes():
    model = ScriptedModel(streaming=False)
    report = asyncio.run(verify_model(model))
    assert report.ok and report.skipped == ("probe_chat",)
    with pytest.raises(AssertionError, match="probe_chat"):
        report.assert_passed(require_all=True)
    disabled = asyncio.run(verify_model(model, check_streaming=True))
    assert disabled.failed == ("streaming",)
    with pytest.raises(TypeError):
        asyncio.run(verify_model(model, live="false"))
    with pytest.raises(ValueError):
        asyncio.run(verify_model(model, timeout=float("nan")))
    assert model.calls == 0


def test_opt_in_covers_stream_tools_and_schema():
    def call(request):
        assert request.tools[0].name == "probe"
        return m.ToolCall("1", "probe", {"ok": True})

    def structured(request):
        assert request.output_schema["required"] == ["ok"]
        return '{"ok":true}'

    model = ScriptedModel("OK", "streaming reply", call, structured)
    report = asyncio.run(
        verify_model(
            model,
            live=True,
            check_streaming=True,
            check_tool_calling=True,
            check_structured_output=True,
        )
    )
    report.assert_passed(require_all=True)
    model.assert_exhausted()


def test_invalid_probe_has_no_payload_or_retry():
    class Broken(ScriptedModel):
        async def stream(self, request):
            yield m.ModelChunk(delta="private")
            yield m.ModelChunk(response=m.ModelResponse(m.Message.assistant("other")))

    model = Broken(ValueError("private"), '{"ok":1}')
    report = asyncio.run(
        verify_model(
            model, live=True, check_streaming=True, check_structured_output=True
        )
    )
    assert report.failed == ("probe_chat", "probe_streaming", "probe_structured_output")
    assert "private" not in repr(report)
    model.assert_exhausted()


def test_model_timeout_and_cancellation():
    async def slow(request):
        await asyncio.Event().wait()

    async def cancel(request):
        raise asyncio.CancelledError()

    model = ScriptedModel(slow)
    assert not asyncio.run(verify_model(model, live=True, timeout=0.01)).ok
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(verify_model(ScriptedModel(cancel), live=True))


def test_tool_validation_never_invokes_and_engine_does_not_execute():
    tool = ScriptedTool("save", side_effect_level="write")
    verify_tool(tool, sample={}).assert_passed(require_all=True)
    assert not verify_tool(tool, sample={"extra": "private"}).ok
    assert tool.calls == 0
    path = Path(__file__).resolve().parents[1] / "examples" / "registered_execution.py"
    engine = runpy.run_path(str(path))["WordCountEngine"]()
    verify_engine(engine, sample_state=3).assert_passed(require_all=True)
    assert not verify_engine(engine, sample_state=-1).ok


@pytest.mark.parametrize("kind", ["conversation", "checkpoint"])
def test_exercise_disposable_store(kind):
    store = (
        m.InMemoryCheckpointStore()
        if kind == "checkpoint"
        else m.InMemoryConversationStore()
    )
    assert asyncio.run(verify_store(store, kind=kind)).skipped == ("round_trip",)
    result = asyncio.run(verify_store(store, kind=kind, exercise=True))
    result.assert_passed(require_all=True)


def test_malformed_store_replay_cleans_up_only_probe():
    class Broken(m.InMemoryConversationStore):
        clear_calls = []

        async def append_once(self, session_id, key, messages):
            await self.append(session_id, messages)
            return True

        async def clear(self, session_id):
            self.clear_calls.append(session_id)
            await super().clear(session_id)

    async def scenario():
        store = Broken()
        await store.append("existing", [m.Message.user("keep")])
        with pytest.raises(TypeError):
            await verify_store(store, kind="conversation", exercise="false")
        assert (await verify_store(store, kind="conversation")).ok
        assert not store.clear_calls
        result = await verify_store(store, kind="conversation", exercise=True)
        assert result.failed == ("round_trip",)
        assert len(store.clear_calls) == 1
        assert await store.load(store.clear_calls[0]) == []
        assert await store.load("existing") == [m.Message.user("keep")]

    asyncio.run(scenario())


def test_preflight_distinguishes_run_lease_from_session_order():
    client = Mock(spec=["lrange", "rpush", "delete", "eval", "get", "set"])
    agent = m.Agent.create(
        model=ScriptedModel(),
        tools=[ScriptedTool("write", side_effect_level="write")],
        instructions="Save.",
        limits=m.RunLimits(max_tool_calls=0),
        conversation_store=m.RedisConversationStore(client),
        checkpoint_store=m.RedisCheckpointStore(client, lease_ttl_seconds=10),
    )
    codes = {item.code for item in preflight(agent)}
    assert {"concurrent_session", "tool_budget"} <= codes
