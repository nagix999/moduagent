"""Offline approval demo. Run python -m examples.tool_approval."""

import asyncio

from moduagent import (
    Agent,
    ApprovalPolicy,
    ExecutionPolicy,
    InMemoryApprovalStore,
    InMemoryCheckpointStore,
    Message,
    ModelCapabilities,
    ModelResponse,
    ToolCall,
    tool,
)


class OfflineModel:
    capabilities = ModelCapabilities(streaming=False)

    async def complete(self, request):
        if request.messages[-1].role.value == "tool":
            return ModelResponse(Message.assistant("Ticket recorded."))
        call = ToolCall("1", "record_ticket", {"title": "Replace keyboard"})
        return ModelResponse(
            Message.assistant(None, (call,)), finish_reason="tool_calls"
        )


async def main():
    tickets = []
    reviews = InMemoryApprovalStore()

    @tool
    async def record_ticket(title: str) -> str:
        """Record a simulated ticket."""
        tickets.append(title)
        return "saved"

    try:
        agent = Agent.create(
            model=OfflineModel(),
            instructions="Record a ticket.",
            tools=[record_ticket],
            checkpoint_store=InMemoryCheckpointStore(),
            execution_policy=ExecutionPolicy(
                "tickets",
                "1",
                approval=ApprovalPolicy(reviews, tools=("record_ticket",)),
            ),
        )
        first = await agent.run("Replace keyboard", session_id="support")
        assert first.approval_id and not tickets
        request = await reviews.get(first.approval_id)
        print(first.explain())

        # Simulate one trusted review of the exact demo operation. In a real
        # application, authenticate the reviewer and authorize the decision.
        expected = ToolCall("1", "record_ticket", {"title": "Replace keyboard"})
        await reviews.decide(
            request.approval_id, approved=request.calls == (expected,), reviewer="demo"
        )
        result = await agent.resume(first.run_id, session_id="support")
        print(result.unwrap())
        assert tickets == ["Replace keyboard"]
    finally:
        reviews.close()


if __name__ == "__main__":
    asyncio.run(main())
