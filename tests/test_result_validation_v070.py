"""Contract failures must precede every public or durable success boundary."""

import asyncio
import json
import runpy
from pathlib import Path

import pytest
from pydantic import BaseModel

from moduagent import (
    Agent,
    AgentConfig,
    AgentRunError,
    DecisionKind,
    EventType,
    ExecutionDecision,
    InMemoryCheckpointStore,
    InMemoryConversationStore,
    Message,
    ModelCapabilities,
    ModelChunk,
    ModelResponse,
    ResultValidator,
    RunLimits,
    StandardDecisionPolicy,
    ToolCall,
    ToolCalledExactlyOnce,
    tool,
)
from moduagent.errors import ConfigurationError


class Model:
    capabilities = ModelCapabilities()

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        item = next(self.replies)
        if isinstance(item, tuple):
            return ModelResponse(
                Message.assistant(None, item), finish_reason="tool_calls"
            )
        return ModelResponse(Message.assistant(item), finish_reason="stop")

    async def stream(self, request):
        response = await self.complete(request)
        if response.message.content:
            yield ModelChunk(delta=response.message.content)
        yield ModelChunk(response=response)


class Answer(BaseModel):
    count: int


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_rejection_keeps_a_decoded_candidate_private(staged, stream):
    async def scenario():
        history = InMemoryConversationStore()
        snapshots = InMemoryCheckpointStore()
        raw = '{"count":99}'
        model = Model("draft", raw) if staged else Model(raw)

        async def verify(answer, context):
            assert context.input == "Q"
            return answer.count == 1

        agent = Agent.create(
            instructions="Answer.",
            model=model,
            output=Answer,
            finalization_mode="always" if staged else "structured_only",
            validators=[ResultValidator("count", "1", verify)],
            conversation_store=history,
            checkpoint_store=snapshots,
        )
        if stream:
            events = [e async for e in agent.stream("Q", session_id="s")]
            assert [e.type for e in events] == [EventType.RUN_FAILED]
            result = events[-1].data["result"]
        else:
            result = await agent.run("Q", session_id="s")
        assert result.output is None
        assert result.recovery_action == "STOP"
        with pytest.raises(AgentRunError) as caught:
            result.unwrap()
        assert caught.value.code == "result_rejected"
        assert caught.value.resumable is False
        assert caught.value.retryable is False
        assert await history.load("s") == [Message.user("Q")]
        assert raw not in [m.content for m in result.messages]
        snapshot = await snapshots.load_snapshot(result.run_id)
        assert not snapshot.finalization_markers.response_generated
        assert raw not in [m.get("content") for m in snapshot.common_state.messages]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("case", "effects"),
    [("missing", 0), ("parallel", 0), ("repeated", 1), ("failed", 1), ("ok", 1)],
)
def test_required_call_is_independent_of_trace_and_blocks_duplicates(case, effects):
    attempts = []

    @tool
    async def collect() -> str:
        """Look up a receipt."""
        attempts.append(1)
        if case == "failed":
            raise ValueError("private")
        return "receipt"

    first = ToolCall("1", "collect", {})
    second = ToolCall("2", "collect", {})
    calls = {
        "missing": [],
        "parallel": [(first, second)],
        "repeated": [(first,), (second,)],
        "failed": [(first,)],
        "ok": [(first,)],
    }
    model = Model(*calls[case], "draft", "approved")
    agent = Agent.create(
        instructions="Verify.",
        model=model,
        tools=[collect],
        requirements=[ToolCalledExactlyOnce("collect")],
        validators=[
            ResultValidator(
                "receipt",
                "1",
                lambda value, ctx: ctx.successful_tools == ("collect",),
            )
        ],
        finalization_mode="always",
        tool_trace_mode="off",
    )
    result = asyncio.run(agent.run("check"))
    assert not result.tool_trace
    assert len(attempts) == effects
    if case == "ok":
        assert result.unwrap() == "approved"
    else:
        assert result.output is None
        assert result.error_summary["code"] == "tool_requirement_failed"
        assert model.calls < 3


@pytest.mark.parametrize("mode", ["always", "structured_only"])
def test_resume_requires_the_same_contract_and_reuses_the_accepted_answer(mode):
    class Capture(InMemoryCheckpointStore):
        saved = None

        async def save_snapshot(self, snapshot):
            await super().save_snapshot(snapshot)
            if self.saved is None and snapshot.finalization_markers.response_generated:
                self.saved = snapshot

    async def scenario():
        store = Capture()
        history = InMemoryConversationStore()
        checks = []
        model = Model("draft", "answer") if mode == "always" else Model("answer")

        def check(value, context):
            checks.append(context.run_id)
            return value == "answer"

        def build(version):
            return Agent.create(
                instructions="Answer.",
                model=model,
                validators=[ResultValidator("answer", version, check)],
                limits=RunLimits(max_model_turns=2 if mode == "always" else 1),
                finalization_mode=mode,
                checkpoint_store=store,
                conversation_store=history,
            )

        first = await build("1").run("Q", session_id="s")
        assert first.unwrap() == "answer"
        await store.save_snapshot(store.saved)
        count = model.calls
        incompatible = await build("2").resume(first.run_id, session_id="s")
        assert incompatible.error_summary and incompatible.output is None
        same = await build("1").resume(first.run_id, session_id="s")
        assert same.unwrap() == "answer"
        assert model.calls == count
        assert checks == [first.run_id]
        assert [m.content for m in await history.load("s")] == ["Q", "answer"]

    asyncio.run(scenario())


@pytest.mark.parametrize("raises", [False, True])
def test_invalid_validator_does_not_expose_exception_or_accept_truthy(raises):
    def broken(value, context):
        if raises:
            raise ValueError("private-evidence")
        return "yes"

    agent = Agent.create(
        model=Model("candidate"),
        instructions="Answer.",
        validators=[ResultValidator("broken", "1", broken)],
    )
    result = asyncio.run(agent.run("hello"))
    assert result.error_summary["code"] == "validator_error"
    assert "private-evidence" not in repr(result)
    assert "candidate" not in repr(result)


def test_validator_timeout_cannot_publish_a_policy_owned_result():
    class Finish(StandardDecisionPolicy):
        async def decide(self, context, response):
            return ExecutionDecision(DecisionKind.FINISH, final_output="owned")

    async def check(value, context):
        assert value == "owned"
        await asyncio.sleep(5)
        return True

    agent = Agent(
        config=AgentConfig("test", "Answer.", limits=RunLimits(timeout_seconds=0.1)),
        model=Model("draft"),
        decision_policy=Finish(),
        validators=[ResultValidator("slow", "1", check)],
    )
    result = asyncio.run(agent.run("hello"))
    assert result.finish_reason.value == "timeout"
    assert result.output is None


def test_contract_errors_are_configuration_errors():
    with pytest.raises(ConfigurationError, match="unknown required tool"):
        Agent.create(
            model=Model(),
            instructions="Answer.",
            requirements=[ToolCalledExactlyOnce("missing")],
        )
    with pytest.raises(ConfigurationError, match="duplicate"):
        Agent.create(
            model=Model(),
            instructions="Answer.",
            validators=[ResultValidator("rule", "v1", lambda v, c: True)] * 2,
        )


@pytest.mark.parametrize(
    ("call", "effect", "code"),
    [
        (True, "BLOCKED", None),
        (False, "BLOCKED", "tool_requirement_failed"),
        (True, "PASSED", "result_rejected"),
    ],
)
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"impact_status": "CONFIRMED"},
        {"rule_payload_alignment": "NONE"},
        {"verdict": "FP_LIKELY", "tuning_candidate": True, "tuning_scope": "q"},
    ],
)
def test_waf_example_checks_evidence_before_success(call, effect, code, changes):
    if changes and call:
        code = "result_rejected"
    path = Path(__file__).resolve().parents[1] / "examples" / "triage_waf_logs.py"
    example = runpy.run_path(str(path))

    class Sink:
        def __init__(self):
            self.events = []

        async def publish(self, event):
            self.events.append(event.type)

    answer = json.dumps(
        dict(
            verdict="INCONCLUSIVE",
            confidence=0.5,
            summary="review",
            attack_families=[],
            rule_payload_alignment="HIGH",
            attack_attempt_likelihood="UNKNOWN",
            target_applicability="UNKNOWN",
            impact_status="UNKNOWN",
            waf_effect=effect,
            risk_score=1,
            tp_evidence=[],
            fp_evidence=[],
            uncertainties=[],
            recommendations=["review"],
            tuning_candidate=False,
        )
    )
    answer = json.dumps({**json.loads(answer), **changes})
    calls = [(ToolCall("1", "collect_waf_evidence", {}),)] if call else []
    model = Model(*calls, "draft", answer)
    sink = Sink()
    run = example["analyze_row"](
        model, example["DEMO_INPUT"], verbose=False, event_sink=sink
    )
    if code:
        with pytest.raises(AgentRunError) as caught:
            asyncio.run(run)
        assert caught.value.code == code
        assert EventType.RUN_COMPLETED not in sink.events
        assert EventType.FINALIZATION_COMPLETED not in sink.events
        assert EventType.RUN_FAILED in sink.events
        if not call:
            assert model.calls == 1
    else:
        assert asyncio.run(run).waf_effect == effect
        assert EventType.RUN_COMPLETED in sink.events
