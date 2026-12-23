import asyncio
from dataclasses import FrozenInstanceError, fields
from inspect import signature

import pytest

import moduagent as m
from moduagent.errors import ConfigurationError
from moduagent.options import ObservabilityConfig, PersistenceConfig
from moduagent.persistence.conversation import append_capability
from moduagent.testing import EventRecorder, ScriptedModel, ScriptedTool, verify_store
from test_execution_policy_v090 import completed
from test_recovery_consistency_v0171 import order_plan


def test_groups_reuse_components_and_keep_configuration_identity():
    config = m.AgentConfig("agent", "Help.")
    history = m.InMemoryConversationStore()
    checkpoints = m.InMemoryCheckpointStore()
    events = EventRecorder()
    storage = PersistenceConfig(
        conversation_store=history,
        checkpoint_store=checkpoints,
    )
    sinks = ObservabilityConfig(event_sink=events)
    grouped = m.Agent.from_config(
        config,
        model=ScriptedModel("done"),
        persistence=storage,
        observability=sinks,
    )
    plain = m.Agent.from_config(
        config,
        model=ScriptedModel("done"),
        conversation_store=history,
        checkpoint_store=checkpoints,
        event_sink=events,
    )
    assert grouped.inspect().agent_fingerprint == plain.inspect().agent_fingerprint
    assert grouped.runtime.checkpoint_store is checkpoints
    assert grouped.runtime.conversation_store is history
    assert asyncio.run(grouped.run("go")).unwrap() == "done"
    assert events.events
    assert "EventRecorder" not in repr(sinks)
    with pytest.raises(FrozenInstanceError):
        storage.checkpoint_store = None
    for options in (PersistenceConfig, ObservabilityConfig):
        for item in fields(options):
            default = signature(m.Agent.create).parameters[item.name].default
            assert default == item.default


@pytest.mark.parametrize(
    "components",
    [
        {"persistence": {}, "observability": None},
        {"observability": PersistenceConfig()},
        {"persistence": PersistenceConfig(), "checkpoint_store": None},
        {"observability": ObservabilityConfig(), "event_sink": None},
    ],
)
def test_ambiguous_configuration_fails_before_execution(components):
    model = ScriptedModel()
    with pytest.raises(TypeError):
        m.Agent.from_config(m.AgentConfig("name", "Help."), model=model, **components)
    assert not model.calls


@pytest.mark.parametrize(
    "flag,method,usable,strict",
    [
        (True, True, True, True),
        (True, False, False, False),
        (False, True, False, False),
        ("missing", True, True, False),
        ("missing", False, False, False),
        (1, True, False, False),
    ],
)
def test_storage_contract_matches_composition(flag, method, usable, strict):
    store = m.InMemoryConversationStore()
    if flag == "missing":
        del store.supports_idempotent_append
    else:
        store.supports_idempotent_append = flag
    if not method:
        store.append_once = None
    support = append_capability(store)
    assert support.usable is usable and support.explicit is strict
    local = asyncio.run(verify_store(store, kind="conversation", exercise=True))
    assert local.ok == (flag is not True or method)
    verified = asyncio.run(
        verify_store(store, kind="conversation", require_idempotent_append=True)
    )
    assert verified.ok is strict

    def build():
        return m.Agent.create(
            model=ScriptedModel(),
            instructions="Run.",
            conversation_store=store,
            checkpoint_store=m.InMemoryCheckpointStore(),
        )

    if usable:
        build()
    else:
        with pytest.raises(ConfigurationError):
            build()


@pytest.mark.parametrize("engine", ["standard", "plan"])
def test_approved_batch_counts_one_request_and_one_invocation(engine):
    async def scenario():
        steps = [m.ToolCall("c", "save"), "done"]
        if engine == "plan":
            steps.insert(0, order_plan())
            steps.insert(2, completed("step"))
        tool = ScriptedTool("save", "ok", side_effect_level="write")
        db = m.InMemoryApprovalStore()
        try:
            agent = m.Agent.from_config(
                m.AgentConfig("agent", "Save."),
                model=ScriptedModel(*steps),
                persistence=PersistenceConfig(
                    checkpoint_store=m.InMemoryCheckpointStore(),
                ),
                execution=engine,
                tools=[tool],
                execution_policy=m.ExecutionPolicy(
                    "review", "1", approval=m.ApprovalPolicy(db)
                ),
            )
            paused = await agent.run("go", session_id="s")
            assert paused.run_usage["tool_requests"] == 1
            assert paused.run_usage["tool_calls"] == tool.calls == 0
            await db.decide(paused.approval_id, approved=True, reviewer="test")
            resumed = await agent.resume(paused.run_id, session_id="s")
            assert resumed.unwrap() == "done"
            assert resumed.run_usage["tool_calls"] == tool.calls == 1
            assert resumed.run_usage["tool_invocations"] == 1
            assert resumed.run_usage["tool_requests"] == 1
            assert resumed.run_usage["tool_rejected"] == 0
        finally:
            db.close()

    asyncio.run(scenario())
