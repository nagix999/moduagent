import asyncio
from contextlib import aclosing, closing

import pytest

import moduagent as m
from test_execution_policy_v090 import Model


@pytest.mark.parametrize("missing", [False, True])
def test_restore_only_a_reference_before_reviewed_write(missing):
    async def scenario():
        refs, writes = {}, []

        @m.tool(side_effect_level="read", idempotent=True)
        async def lookup():
            """Read a private value."""
            return "value-42"

        @m.tool(side_effect_level="write")
        async def save():
            """Save an entry."""
            writes.append(1)
            return "saved"

        async def capture(info):
            assert info.run_id and info.session_id == "s"
            refs["ref-1"] = info.tool_messages[0].content
            return "ref-1"

        def restore(ref, info):
            assert info.previous_ref == ref
            return refs.get(ref)

        model = Model(m.ToolCall("a", "lookup", {}), m.ToolCall("b", "save", {}), "ok")
        cp = m.InMemoryCheckpointStore()
        history = m.InMemoryConversationStore()
        with closing(m.InMemoryApprovalStore()) as db:
            policy = m.ExecutionPolicy(
                "review",
                "1",
                approval=m.ApprovalPolicy(db, tools=("save",)),
                resume_context=m.ResumeContextPolicy("order", "1", capture, restore),
            )
            agent = m.Agent.create(
                model=model,
                instructions="Record.",
                tools=[lookup, save],
                checkpoint_store=cp,
                conversation_store=history,
                execution_policy=policy,
            )
            first = await agent.run("Q", session_id="s", store_history=False)
            snap = await cp.load_snapshot(first.run_id)
            assert "ref-1" in snap.to_json() and "value-42" not in snap.to_json()
            await db.decide(first.approval_id, approved=True, reviewer="alice")
            if missing:
                refs.clear()
            result = await agent.resume(first.run_id, session_id="s")
            if missing:
                assert result.error_summary["code"] == "approval_context_unavailable"
                assert not writes
                assert (await db.get(first.approval_id)).status == "approved"
            else:
                assert result.unwrap() == "ok" and writes == [1]
                assert "value-42" in repr(model.requests[-1].messages)
            assert "value-42" not in repr(result.messages)
            assert not await history.load("s")

    asyncio.run(scenario())


def test_history_disabled_skips_existing_session_and_stream():
    async def scenario():
        model = Model("first", "second", "third")
        history = m.InMemoryConversationStore()
        agent = m.Agent.create(
            model=model, instructions="Help.", conversation_store=history
        )
        await agent.run("prior", session_id="s")
        before = await history.load("s")
        args = {"session_id": "s", "store_history": False}
        assert await agent.ask("now", **args) == "second"
        assert [s async for s in agent.stream_text("next", **args)] == ["third"]
        assert await history.load("s") == before
        assert all("prior" not in repr(r.messages) for r in model.requests[1:])

    asyncio.run(scenario())


class Echo:
    capabilities = m.ModelCapabilities(streaming=False)

    async def complete(self, request):
        content = request.messages[-1].content
        await asyncio.sleep(0)
        return m.ModelResponse(
            m.Message.assistant(content), usage={"input_tokens": 4, "output_tokens": 2}
        )


def test_lazy_indexed_results_and_usage():
    async def scenario():
        agent = m.Agent.create(model=Echo(), instructions="Repeat.")
        consumed = []

        def source():
            for n in range(50):
                consumed.append(n)
                yield str(n)

        items = {}
        usage = m.BatchUsage()
        async for i, result in agent.iter_many(source(), max_concurrency=3):
            assert len(consumed) - len(items) <= 3
            items[i] = result.unwrap()
            usage = usage.add(result)
        assert items == {i: str(i) for i in range(50)}
        assert usage == m.BatchUsage(50, 50, 0, 50, 0, 200, 100, 300)
        results = await agent.run_many(["a", "b"], store_history=False)
        assert m.BatchUsage.from_results(results).total_tokens == 12
        for item in results:
            assert not await agent.runtime.conversation_store.load(item.session_id)

    asyncio.run(scenario())


def test_slow_async_input_does_not_delay_results_or_leak_pending_reads():
    async def scenario():
        agent = m.Agent.create(model=Echo(), instructions="Repeat.")
        closed = asyncio.Event()

        async def source():
            try:
                yield "one"
                await asyncio.Event().wait()
            finally:
                closed.set()

        async with aclosing(agent.iter_many(source(), max_concurrency=2)) as results:
            index, result = await asyncio.wait_for(anext(results), 2)
            assert index == 0 and result.unwrap() == "one"
        assert closed.is_set()

    asyncio.run(scenario())


def test_iter_many_cancels_started_workers():
    async def scenario():
        started = asyncio.Event()
        closed = asyncio.Event()

        class Slow(Echo):
            async def complete(self, request):
                if request.messages[-1].content == "fast":
                    await started.wait()
                    return await super().complete(request)
                try:
                    started.set()
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        agent = m.Agent.create(model=Slow(), instructions="Repeat.")
        async with aclosing(agent.iter_many(["slow", "fast"])) as results:
            assert (await asyncio.wait_for(anext(results), 2))[0] == 1
        assert closed.is_set()

    asyncio.run(scenario())


def test_plan_injects_resolved_data_only_in_model_requests():
    from test_tool_approval_v0100 import Scenario

    async def scenario():
        s = Scenario("plan")

        @m.tool
        async def record(value: str) -> str:
            """Record one value."""
            s.writes.append(value)
            return "saved"

        policy = m.ExecutionPolicy(
            "review",
            "1",
            approval=m.ApprovalPolicy(s.reviews),
            resume_context=m.ResumeContextPolicy(
                "context", "1", lambda info: "ref", lambda ref, info: "private-data"
            ),
        )
        agent = m.Agent.create(
            instructions="Record.",
            model=s.model,
            execution="plan",
            tools=[record],
            checkpoint_store=s.checkpoints,
            execution_policy=policy,
        )
        first = await agent.run("Q", session_id="s")
        await s.reviews.decide(first.approval_id, approved=True, reviewer="alice")
        result = await agent.resume(first.run_id, session_id="s")
        assert result.unwrap() == "ok"
        assert "private-data" in repr(s.model.requests[-1].messages)
        assert "private-data" not in repr(result.messages)
        assert len(s.writes) == 1
        s.reviews.close()

    asyncio.run(scenario())
