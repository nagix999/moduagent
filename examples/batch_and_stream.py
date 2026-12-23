"""Independent sessions and public text. Run python -m examples.batch_and_stream."""

import asyncio

from moduagent import Agent, FinishReason, Message, ModelCapabilities, ModelResponse


class OfflineEcho:
    capabilities = ModelCapabilities(streaming=False)

    async def complete(self, request):
        text = request.messages[-1].content
        return ModelResponse(Message.assistant(text), finish_reason="stop")


async def main():
    agent = Agent.create(model=OfflineEcho(), instructions="Repeat the input.")
    results = await agent.run_many(["first", "second", "third"], max_concurrency=2)
    for result in results:
        if result.finish_reason is FinishReason.COMPLETED:
            print(result.unwrap())
        else:
            print(result.explain(), result.recovery_action)
    assert len({r.session_id for r in results}) == 3

    async for text in agent.stream_text("public text"):
        print(text, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
