"""Check extension points locally with python -m examples.extension_checks."""

import asyncio

from moduagent import Agent, AgentConfig, InMemoryCheckpointStore, tool
from moduagent.testing import ScriptedModel, verify_model, verify_store, verify_tool


@tool(side_effect_level="read")
def count(text: str) -> int:
    """Count words."""
    return len(text.split())


async def main() -> None:
    config = AgentConfig(name="demo", instructions="Count words.")
    model = ScriptedModel("Two.")
    checks = await verify_model(model, check_streaming=True)
    checks.assert_passed()
    print("Skipped before connecting:", checks.skipped)
    verify_tool(count, sample={"text": "hello world"}).assert_passed(require_all=True)
    store = InMemoryCheckpointStore()
    report = await verify_store(store, kind="checkpoint", exercise=True)
    report.assert_passed(require_all=True)
    agent = Agent.from_config(
        config, model=model, tools=[count], checkpoint_store=store
    )
    print(await agent.ask("How many words in 'hello world'?"))
    model.assert_exhausted()


if __name__ == "__main__":
    asyncio.run(main())
