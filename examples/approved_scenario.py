"""Run an approved two-tool scenario offline. No tokens or external writes."""

import asyncio
from contextlib import closing

from pydantic import BaseModel

import moduagent as m
from moduagent.testing import RunReport, ScriptedModel, verify_scenario


class Confirmation(BaseModel):
    receipt: str
    units: int


async def run_scenario(*, lost_reply=False):
    records = {}
    context_by_run = {}
    log = []
    history = m.InMemoryConversationStore()

    @m.tool(side_effect_level="read", idempotent=True)
    async def available():
        """Check stock."""
        log.append("available")
        return "stock=7"

    @m.tool(side_effect_level="write")
    async def reserve(context: m.ToolExecutionContext, units: int):
        """Reserve units."""
        log.append("reserve")
        records[context.idempotency_key] = units
        if lost_reply:
            raise TimeoutError("response lost")
        return "receipt=R42"

    def capture(info):
        assert "stock=7" in info.tool_messages[0].content
        context_by_run[(info.run_id, info.session_id)] = "stock=7"
        return "summary"

    def restore(ref, info):
        assert ref == "summary"
        return context_by_run[(info.run_id, info.session_id)]

    def choose(request):
        assert "stock=7" in request.messages[-1].content
        return m.ToolCall("second", "reserve", {"units": 3})

    def confirm(request):
        text = " ".join(message.content or "" for message in request.messages)
        assert "stock=7" in text and "receipt=R42" in text
        return "Reserved 3. Receipt R42."

    def finalize(request):
        assert not request.tools and request.output_schema
        return '{"receipt":"R42","units":3}'

    def build(reviews, store, model):
        return m.Agent.create(
            instructions="Check stock, then reserve and confirm.",
            model=model,
            tools=[available, reserve],
            output=Confirmation,
            requirements=[
                m.ToolCalledExactlyOnce("available"),
                m.ToolCalledExactlyOnce("reserve"),
            ],
            conversation_store=history,
            checkpoint_store=store,
            execution_policy=m.ExecutionPolicy(
                "stock",
                "1",
                approval=m.ApprovalPolicy(reviews, tools=("reserve",)),
                resume_context=m.ResumeContextPolicy("stock", "1", capture, restore),
            ),
        )

    with closing(m.InMemoryApprovalStore()) as reviews:
        first = ScriptedModel(m.ToolCall("first", "available"), choose)
        source = m.InMemoryCheckpointStore()
        agent = build(reviews, source, first)
        pending = await agent.run("Reserve three.", session_id="s", store_history=False)
        assert pending.approval_id and log == ["available"]
        ticket = await reviews.get(pending.approval_id)
        assert ticket.calls[0].arguments == {"units": 3}
        first.assert_exhausted()

        data = (await source.load_snapshot(pending.run_id)).to_json()
        target = m.InMemoryCheckpointStore()
        await target.save_snapshot(m.RunSnapshot.from_json(data))
        second = ScriptedModel() if lost_reply else ScriptedModel(confirm, finalize)
        agent = build(reviews, target, second)
        await reviews.decide(pending.approval_id, approved=True, reviewer="demo")
        result = await agent.resume(pending.run_id, session_id="s")
        second.assert_exhausted()
        assert log == ["available", "reserve"]
        assert not await history.load("s")
        correct = list(records.values()) == [3]
        if lost_reply:
            view = await agent.get_run_status(pending.run_id, session_id="s")
            assert not view.can_resume and view.requires_reconciliation
            correct = correct and view.reconciliation_keys == tuple(records)
        else:
            expected = Confirmation(receipt="R42", units=3)
            correct = correct and result.unwrap() == expected
        report = RunReport.from_result(result, check_passed=correct)
        verify_scenario(
            report,
            finish_reason="error" if lost_reply else "completed",
            recovery_action="RECONCILE" if lost_reply else None,
            tool_order=("available", "reserve"),
            tool_invocations=2,
            tool_failures=int(lost_reply),
            tool_rejected=0,
            max_model_turns=2 if lost_reply else 4,
            require_check=True,
        ).assert_passed()
        return report


if __name__ == "__main__":
    for lost in (False, True):
        print(asyncio.run(run_scenario(lost_reply=lost)).to_json())
