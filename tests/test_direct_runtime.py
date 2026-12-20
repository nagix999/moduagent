"""The historical entry point and Agent composition use the same engine loop."""

from __future__ import annotations

import asyncio

from moduagent import (
    AgentConfig,
    AgentRuntime,
    EventType,
    InMemoryCheckpointStore,
    InMemoryConversationStore,
    Message,
    ModelCapabilities,
    ModelResponse,
    NoopEventSink,
    Plan,
    PlanAndExecutePolicy,
    PlanStep,
    RunContext,
    RunCoordinator,
    RunRequest,
    StandardDecisionPolicy,
    TextOutputCodec,
    ToolExecutor,
)
from moduagent.runtime.runtime import AgentRuntime as HistoricalRuntime


class PolicyProxy:
    def __init__(self, policy):
        self.policy = policy

    def __getattr__(self, name):
        return getattr(self.policy, name)


class Script:
    capabilities = ModelCapabilities(streaming=False)

    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        return ModelResponse(Message.assistant(next(self.answers)))


def _runtime(policy, model, store):
    return HistoricalRuntime(
        config=AgentConfig("direct", "Answer."),
        model=model,
        decision_policy=policy,
        tool_executor=ToolExecutor(()),
        conversation_store=InMemoryConversationStore(),
        output_codec=TextOutputCodec(),
        event_sink=NoopEventSink(),
        checkpoint_store=store,
    )


def test_direct_runtime_resumes_unbound_context_without_engine_metadata() -> None:
    async def scenario() -> None:
        store = InMemoryCheckpointStore()
        question = Message.user("hello")
        context = RunContext(
            run_id="legacy-run",
            request=RunRequest("hello", "s"),
            messages=[Message.system("Answer."), question],
            new_messages=[question],
            current_run_start=1,
            step=1,
            policy_state={"policy": "standard"},
        )
        await store.save(context.run_id, context)
        snapshot = await store.load_snapshot(context.run_id)
        assert snapshot.agent_fingerprint == "legacy-unbound"
        model = Script("restored")
        runtime = _runtime(PolicyProxy(StandardDecisionPolicy()), model, store)
        assert HistoricalRuntime is AgentRuntime
        assert RunCoordinator._run is AgentRuntime._run
        result = await runtime.execute(RunRequest("", "s", resume_run_id="legacy-run"))
        assert result.output == "restored"
        assert model.calls == 1
        assert await store.load_snapshot(context.run_id) is None

    asyncio.run(scenario())


def test_direct_plan_uses_one_terminal_event_and_replays_completed_steps() -> None:
    class Planner:
        async def create(self, context):
            return Plan(
                [
                    PlanStep(
                        step_id="s1", objective="answer", completion_criteria=["done"]
                    )
                ]
            )

        async def revise(self, context, plan, feedback):
            raise AssertionError("unexpected replan")

    async def scenario() -> None:
        model = Script(
            '{"step_id":"s1","status":"completed","completion_evidence":["done"]}',
            "done",
        )
        store = InMemoryCheckpointStore()
        policy = PolicyProxy(PlanAndExecutePolicy(Planner()))
        runtime = _runtime(policy, model, store)
        events = [
            event
            async for event in runtime.stream(
                RunRequest("answer", "s"), include_internal=True
            )
        ]
        assert {e.engine_id for e in events} == {"plan"}
        assert [e.type for e in events].count(EventType.RUN_COMPLETED) == 1
        result = events[-1].data["result"]
        assert result.output == "done"
        assert model.calls == 2
        snapshot = await store.load_snapshot(result.run_id)
        assert snapshot.engine.engine_id == "plan"
        fresh = _runtime(PlanAndExecutePolicy(Planner()), model, store)
        restored = await fresh.execute(RunRequest("", "s", resume_run_id=result.run_id))
        assert restored.output == "done"
        assert model.calls == 2

    asyncio.run(scenario())
