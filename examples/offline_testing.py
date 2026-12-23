"""Run a repeatable local scenario with no external model or tool calls."""

import asyncio
from contextlib import closing

from moduagent import (
    Agent,
    ApprovalPolicy,
    EventType,
    ExecutionPolicy,
    InMemoryApprovalStore,
    InMemoryCheckpointStore,
    ToolCall,
)
from moduagent.testing import (
    EventRecorder,
    RunReport,
    ScriptedModel,
    ScriptedTool,
    preflight,
)


async def main() -> None:
    model = ScriptedModel(ToolCall("one", "save", {}), "Recorded")
    save = ScriptedTool("save", "ok", side_effect_level="write")
    recorder = EventRecorder()
    with closing(InMemoryApprovalStore()) as reviews:
        agent = Agent.create(
            instructions="Save once and confirm.",
            model=model,
            tools=[save],
            event_sink=recorder,
            checkpoint_store=InMemoryCheckpointStore(),
            execution_policy=ExecutionPolicy(
                "demo", "1", approval=ApprovalPolicy(reviews)
            ),
        )
        assert not preflight(agent)
        paused = await agent.run("Save", session_id="test", store_history=False)
        assert paused.approval_id and save.calls == 0
        await reviews.decide(paused.approval_id, approved=True, reviewer="test")
        result = await agent.resume(paused.run_id, session_id="test")
        recorder.assert_order(
            EventType.RUN_PAUSED, EventType.TOOL_STARTED, EventType.RUN_COMPLETED
        )
        model.assert_exhausted()
        save.assert_exhausted()
        report = RunReport.from_result(
            result, check_passed=result.unwrap() == "Recorded"
        )
        report.assert_within(model_turns=2, tool_calls=1)
        print(report.to_json())


if __name__ == "__main__":
    asyncio.run(main())
