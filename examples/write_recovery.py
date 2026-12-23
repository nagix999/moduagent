"""Offline lost-response example. The application owns the operation ledger."""

import asyncio

from moduagent import (
    Agent,
    ToolCall,
    ToolExecutionContext,
    ToolOutcome,
    check_tool_outcomes,
    tool,
)
from moduagent.testing import ScriptedModel


async def main():
    # In production, use durable storage and atomic idempotency at the target.
    ledger = {}
    receipts = {}
    # Host-authorized identity, outside the model's tool parameters.
    order_id = "order-42"

    @tool(side_effect_level="write")
    async def save(context: ToolExecutionContext):
        """Save the authorized order."""
        operation = context.operation_key("shop-A:create", order_id)
        ledger[context.idempotency_key] = operation
        receipts.setdefault(operation, "receipt-42")
        raise TimeoutError("reply lost")

    async def lookup(key):
        if ledger.get(key) in receipts:
            return ToolOutcome.APPLIED
        return ToolOutcome.UNKNOWN

    model = ScriptedModel(ToolCall("one", "save"), ToolCall("two", "save"))
    agent = Agent.create(model=model, tools=[save], instructions="Save the order.")
    result = await agent.run("Save my order.")
    assert result.recovery_action == "RECONCILE"
    checks = await check_tool_outcomes(result, lookup)
    assert len(checks) == 1 and checks[0].outcome == ToolOutcome.APPLIED
    assert model.calls == len(ledger) == len(receipts) == 1
    print(result.recovery_action, checks[0].outcome)


if __name__ == "__main__":
    asyncio.run(main())
