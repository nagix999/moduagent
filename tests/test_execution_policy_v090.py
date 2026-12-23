"""Execution boundaries, recovery and custom engine opt-in."""

import asyncio
import json
import runpy
from pathlib import Path

import pytest

from moduagent import (
    Agent,
    EventType,
    ExecutionPolicy,
    ExecutionRegistry,
    FinishReason,
    InMemoryCheckpointStore,
    InMemoryConversationStore,
    Message,
    ModelCapabilities,
    ModelChunk,
    ModelResponse,
    ResultValidator,
    RunLimits,
    ToolCall,
    ValidationAction,
    ValidationResult,
    tool,
)
from moduagent.errors import ConfigurationError
from moduagent.execution import EngineEmission, EngineOutcome


class Model:
    capabilities = ModelCapabilities()

    def __init__(self, *answers):
        self.answers = iter(answers)
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        item = next(self.answers)
        if isinstance(item, ToolCall):
            return ModelResponse(
                Message.assistant(None, (item,)), finish_reason="tool_calls"
            )
        return ModelResponse(Message.assistant(item), finish_reason="stop")

    async def stream(self, request):
        response = await self.complete(request)
        if response.message.content:
            yield ModelChunk(delta=response.message.content)
        yield ModelChunk(response=response)


def decision(action):
    return ValidationResult(False, "rule_1", action, "private guidance")


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("budget", [0, 1, 2])
def test_regeneration_is_bounded_private_and_tool_free(staged, budget):
    async def scenario():
        history = InMemoryConversationStore()
        store = InMemoryCheckpointStore()
        replies = ["secret1", "secret2", "approved"]
        model = Model(*(["draft"] if staged else []), *replies)
        agent = Agent.create(
            instructions="Answer.",
            model=model,
            execution_policy=ExecutionPolicy("policy", "1", max_regenerations=budget),
            validators=[
                ResultValidator(
                    "gate",
                    "1",
                    lambda value, ctx: value == "approved" or decision("regenerate"),
                ),
            ],
            finalization_mode="always" if staged else "structured_only",
            conversation_store=history,
            checkpoint_store=store,
        )
        events = [e async for e in agent.stream("Q", session_id="s")]
        result = events[-1].data["result"]
        assert len(model.requests) == 1 + budget + int(staged)
        for request in model.requests[1 + int(staged) :]:
            assert not request.tools
            assert "secret" not in str(request.messages)
            assert "private guidance" in str(request.messages)
        for private in ("secret", "private guidance"):
            assert private not in repr(events)
            assert private not in repr(await history.load("s"))
        if budget == 2:
            assert result.unwrap() == "approved"
            assert [e.data["delta"] for e in events[:-1]] == ["approved"]
            assert [m.content for m in await history.load("s")] == ["Q", "approved"]
        else:
            assert result.output is None
            assert result.error_summary["validation_action"] == "regenerate"
            assert result.recovery_action == "STOP"
            assert len(events) == 1
            snapshot = await store.load_snapshot(result.run_id)
            assert "secret" not in repr(snapshot.common_state.messages)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "stage", ["before_model", "after_model", "before_tools", "after_tools"]
)
def test_hook_denial_precedes_next_operation_and_preserves_write_intent(stage):
    calls = []

    @tool
    async def record(value: int) -> str:
        """Record a value."""
        calls.append(value)
        return "done"

    async def check(value, context):
        assert context.stage == stage
        assert context.session_id == "session"
        assert context.attempt == 1
        return decision(ValidationAction.REVIEW)

    model = Model(ToolCall("1", "record", {"value": 1}), "answer")
    agent = Agent.create(
        model=model,
        instructions="Record.",
        tools=[record],
        execution_policy=ExecutionPolicy("gate", "1", **{stage: check}),
    )
    result = asyncio.run(agent.run("Q", session_id="session"))
    assert result.output is None
    assert result.error_summary["validation_code"] == "rule_1"
    assert result.error_summary["validation_action"] == "review"
    assert "private guidance" not in repr(result)
    assert len(model.requests) == int(stage != "before_model")
    assert calls == ([1] if stage == "after_tools" else [])
    assert result.recovery_action == (
        "RECONCILE" if stage == "after_tools" else "MANUAL_REVIEW"
    )


def test_mutating_hook_sees_a_copy_and_regeneration_never_repeats_a_tool():
    calls = []

    @tool
    async def record(value: int) -> str:
        """Record a value."""
        calls.append(value)
        return "done"

    def check(batch, ctx):
        batch[0].arguments["value"] = 5
        return ValidationResult(True)

    model = Model(ToolCall("1", "record", {"value": 1}), "draft", "bad", "ok")
    agent = Agent.create(
        model=model,
        instructions="Record.",
        tools=[record],
        finalization_mode="always",
        execution_policy=ExecutionPolicy(
            "gate", "1", before_tools=check, max_regenerations=1
        ),
        validators=[
            ResultValidator(
                "only_ok", "1", lambda x, ctx: x == "ok" or decision("regenerate")
            )
        ],
    )
    assert asyncio.run(agent.run("Q")).unwrap() == "ok"
    assert calls == [1]
    assert not model.requests[-1].tools


@pytest.mark.parametrize("execution", ["standard", "plan"])
@pytest.mark.parametrize("invalid", [True, False])
def test_model_hook_cannot_be_ignored_or_request_more_work(execution, invalid):
    model = Model("unapproved")
    policy = ExecutionPolicy(
        "gate",
        "1",
        after_model=lambda x, ctx: decision("replan" if invalid else "review"),
    )
    agent = Agent.create(
        model=model, instructions="Q", execution=execution, execution_policy=policy
    )
    result = asyncio.run(agent.run("Q"))
    assert len(model.requests) == 1
    assert result.error_summary["code"] == (
        "validator_error" if invalid else "result_rejected"
    )
    assert result.recovery_action == ("STOP" if invalid else "MANUAL_REVIEW")


def plan(step):
    return json.dumps(
        {
            "steps": [
                {
                    "step_id": step,
                    "objective": "inspect",
                    "completion_criteria": ["inspected"],
                    "expected_output": "result",
                    "dependencies": [],
                    "allowed_tools": [],
                }
            ]
        }
    )


def completed(step):
    return json.dumps(
        {
            "step_id": step,
            "status": "completed",
            "facts": ["inspected"],
            "completion_evidence": ["inspected"],
        }
    )


@pytest.mark.parametrize("allow,limit", [(True, 0), (False, 1), (True, 1)])
def test_plan_final_validation_can_request_a_bounded_revision(allow, limit):
    model = Model(
        plan("first"),
        completed("first"),
        "reject",
        plan("next"),
        completed("next"),
        "ok",
    )
    agent = Agent.create(
        model=model,
        instructions="Check.",
        execution="plan",
        limits=RunLimits(max_steps=2, max_replans=limit, max_model_turns=6),
        execution_policy=ExecutionPolicy("gate", "1", allow_replan=allow),
        validators=[
            ResultValidator(
                "check", "1", lambda x, ctx: x == "ok" or decision("replan")
            )
        ],
    )
    result = asyncio.run(agent.run("Q"))
    if allow and limit:
        assert result.unwrap() == "ok"
        assert len(model.requests) == 6
        assert "rule_1" in str(model.requests[3].messages)
        assert "private guidance" not in str(model.requests[3].messages)
    else:
        assert result.error_summary["validation_action"] == "replan"
        assert len(model.requests) == 3


@pytest.mark.parametrize("mode", ["accepted", "rejected", "message", "event"])
def test_custom_engine_must_only_return_an_outcome(mode):
    path = Path(__file__).resolve().parents[1] / "examples" / "registered_execution.py"
    example = runpy.run_path(str(path))

    class Engine(example["WordCountEngine"]):
        outcome_only = True

        async def execute(self, context, state, services):
            if mode == "message":
                context.run.add_message(Message.assistant("private candidate"))
            if mode == "event":
                from moduagent import AgentEvent

                yield EngineEmission(
                    event=AgentEvent(
                        EventType.MODEL_DELTA,
                        context.run.run_id,
                        {"delta": "private candidate"},
                    )
                )
            yield EngineEmission(
                outcome=EngineOutcome(FinishReason.COMPLETED, output=state)
            )

    async def scenario():
        history = InMemoryConversationStore()
        registry = ExecutionRegistry()
        registry.register("word-count", Engine)
        agent = Agent.create(
            model=example["OfflineModel"](),
            instructions="Count.",
            execution="word-count",
            execution_registry=registry,
            conversation_store=history,
            validators=[
                ResultValidator("check", "1", lambda x, ctx: mode != "rejected")
            ],
        )
        events = [e async for e in agent.stream("two words", session_id="s")]
        assert len(events) == 1
        assert "private candidate" not in repr(events)
        assert "private candidate" not in repr(await history.load("s"))
        result = events[-1].data["result"]
        if mode == "accepted":
            assert result.unwrap() == 2
        else:
            assert result.output is None
            assert result.error_summary

    asyncio.run(scenario())


def test_bad_config_and_mixed_decisions_fail_closed():
    with pytest.raises(ValueError):
        ValidationResult(True, action="stop")
    with pytest.raises(ValueError):
        ValidationResult(False, code="not a public ID")
    with pytest.raises(ConfigurationError):
        ExecutionPolicy("gate", "1", max_regenerations=-1)
    with pytest.raises(ConfigurationError, match="Plan"):
        Agent.create(
            model=Model(),
            instructions="Q",
            execution_policy=ExecutionPolicy("gate", "1", allow_replan=True),
        )


def test_regeneration_spends_the_existing_model_budget():
    model = Model("bad", "unreachable")
    agent = Agent.create(
        instructions="Answer.",
        model=model,
        limits=RunLimits(max_model_turns=1),
        execution_policy=ExecutionPolicy("gate", "1", max_regenerations=2),
        validators=[ResultValidator("cap", "1", lambda x, ctx: decision("regenerate"))],
    )
    result = asyncio.run(agent.run("Q"))
    assert result.finish_reason is FinishReason.MAX_MODEL_TURNS
    assert len(model.requests) == 1
    assert result.output is None


def test_replan_does_not_follow_a_mutating_tool():
    writes = []

    @tool
    async def record() -> str:
        """Record the inspection."""
        writes.append(1)
        return "recorded"

    payload = json.loads(plan("first"))
    payload["steps"][0]["allowed_tools"] = ["record"]
    model = Model(
        json.dumps(payload),
        ToolCall("1", "record", {}),
        completed("first"),
        "reject",
    )
    agent = Agent.create(
        model=model,
        instructions="Record.",
        tools=[record],
        execution="plan",
        limits=RunLimits(max_steps=2, max_replans=1, max_model_turns=9),
        execution_policy=ExecutionPolicy("gate", "1", allow_replan=True),
        validators=[ResultValidator("check", "1", lambda x, ctx: decision("replan"))],
    )
    result = asyncio.run(agent.run("Q"))
    assert writes == [1]
    assert result.error_summary["validation_action"] == "replan"
    assert result.recovery_action == "RECONCILE"
    assert len(model.requests) == 4


def test_policy_version_and_budget_are_checked_before_replay():
    class Capture(InMemoryCheckpointStore):
        saved = None

        async def save_snapshot(self, snapshot):
            await super().save_snapshot(snapshot)
            if self.saved is None and snapshot.finalization_markers.response_generated:
                self.saved = snapshot

    async def scenario():
        store = Capture()
        history = InMemoryConversationStore()
        model = Model("bad", "ok")
        seen = []

        def build(version="1", budget=1):
            def check(request, context):
                seen.append(context.phase)
                return True

            return Agent.create(
                instructions="Answer.",
                model=model,
                execution_policy=ExecutionPolicy(
                    "gate", version, max_regenerations=budget, before_model=check
                ),
                validators=[
                    ResultValidator(
                        "check", "1", lambda x, ctx: x == "ok" or decision("regenerate")
                    )
                ],
                conversation_store=history,
                checkpoint_store=store,
            )

        first = await build().run("Q", session_id="s")
        assert first.unwrap() == "ok"
        assert "private guidance" not in repr(store.saved)
        await store.save_snapshot(store.saved)
        for incompatible in (build("2"), build(budget=2)):
            rejected = await incompatible.resume(first.run_id, session_id="s")
            assert rejected.output is None
            assert rejected.error_summary
        replay = await build().resume(first.run_id, session_id="s")
        assert replay.unwrap() == "ok"
        assert seen == ["act", "finalize"]
        assert [m.content for m in await history.load("s")] == ["Q", "ok"]

    asyncio.run(scenario())


def test_after_model_denial_does_not_stream_unreviewed_draft_text():
    async def scenario():
        model = Model("restricted draft")
        agent = Agent.create(
            model=model,
            instructions="Check.",
            finalization_mode="always",
            execution_policy=ExecutionPolicy(
                "gate", "1", after_model=lambda response, ctx: False
            ),
        )
        events = [event async for event in agent.stream_all("Q")]
        assert "restricted draft" not in repr(events)
        assert events[-1].data["result"].error_summary["code"] == "result_rejected"
        assert len(model.requests) == 1

    asyncio.run(scenario())


def test_unexpected_hook_failure_cannot_trigger_retry_or_publish_an_exception():
    def broken(request, ctx):
        raise RuntimeError("sensitive application error")

    model = Model("unreachable")
    agent = Agent.create(
        model=model,
        instructions="Check.",
        execution_policy=ExecutionPolicy("gate", "1", before_model=broken),
    )
    result = asyncio.run(agent.run("Q"))
    assert not model.requests
    assert result.error_summary["code"] == "validator_error"
    assert result.recovery_action == "STOP"
    assert "sensitive application error" not in repr(result)
