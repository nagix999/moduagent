from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from contextlib import closing

import pytest
from pydantic import BaseModel

import moduagent as m
from moduagent import Message, ModelRequest, OllamaClient, VLLMClient
from moduagent.testing import RunReport, verify_scenario


_PROMPT = "Reply with only the word pong."


def _required_environment(*names: str) -> Mapping[str, str]:
    values = {name: os.getenv(name, "").strip() for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        pytest.skip(f"live model environment is not configured: {', '.join(missing)}")
    return values


def _request() -> ModelRequest:
    return ModelRequest(messages=(Message.user(_PROMPT),))


async def _smoke_complete(client: VLLMClient | OllamaClient) -> None:
    async with client:
        response = await client.complete(_request())

    assert response.message.content is not None
    assert response.message.content.strip()


async def _smoke_stream(client: VLLMClient | OllamaClient) -> None:
    deltas: list[str] = []
    final_responses = []

    async with client:
        async for chunk in client.stream(_request()):
            if chunk.delta:
                deltas.append(chunk.delta)
            if chunk.response is not None:
                final_responses.append(chunk.response)

    assert deltas
    assert len(final_responses) == 1
    assert final_responses[0].message.content == "".join(deltas)


def _vllm_client() -> VLLMClient:
    env = _required_environment("VLLM_BASE_URL", "VLLM_MODEL")
    return VLLMClient(
        base_url=env["VLLM_BASE_URL"],
        model=env["VLLM_MODEL"],
        api_key=os.getenv("VLLM_API_KEY", "").strip() or None,
        default_options={"temperature": 0, "max_tokens": 128},
    )


def _ollama_client() -> OllamaClient:
    env = _required_environment("OLLAMA_BASE_URL", "OLLAMA_MODEL")
    return OllamaClient(
        base_url=env["OLLAMA_BASE_URL"],
        model=env["OLLAMA_MODEL"],
        default_options={"temperature": 0, "num_predict": 128},
    )


def test_vllm_complete_live() -> None:
    asyncio.run(_smoke_complete(_vllm_client()))


def test_vllm_stream_live() -> None:
    asyncio.run(_smoke_stream(_vllm_client()))


def test_ollama_complete_live() -> None:
    asyncio.run(_smoke_complete(_ollama_client()))


def test_ollama_stream_live() -> None:
    asyncio.run(_smoke_stream(_ollama_client()))


class Ticket(BaseModel):
    receipt: int


async def _reviewed_ticket(client, directory):
    calls = []

    @m.tool(side_effect_level="write")
    async def create_ticket():
        """Create one local demo ticket and return its numeric receipt."""
        calls.append("ticket")
        return {"receipt": 7319}

    def build(reviews, checkpoints):
        return m.Agent.create(
            model=client,
            instructions=(
                "Call create_ticket exactly once, with no arguments. "
                "After you receive the tool result, do not call any more tools. "
                "Return the receipt from the tool in the JSON field receipt."
            ),
            tools=[create_ticket],
            requirements=[m.ToolCalledExactlyOnce("create_ticket")],
            output=Ticket,
            checkpoint_store=checkpoints,
            execution_policy=m.ExecutionPolicy(
                "demo", "1", approval=m.ApprovalPolicy(reviews)
            ),
            limits=m.RunLimits(
                max_tool_calls=1,
                max_model_turns=4,
                timeout_seconds=180,
            ),
        )

    path = directory / "reviews.db"
    async with client:
        first = m.InMemoryCheckpointStore()
        with closing(m.SQLiteApprovalStore(path)) as reviews:
            agent = build(reviews, first)
            paused = await agent.run(
                "Call create_ticket now. Tell me its receipt.", session_id="demo"
            )
            assert paused.approval_id and not calls, paused.explain()
            ticket = await reviews.get(paused.approval_id)
            assert len(ticket.calls) == 1
            assert ticket.calls[0].name == "create_ticket"
            assert not ticket.calls[0].arguments
            data = (await first.load_snapshot(paused.run_id)).to_json()

        restored = m.InMemoryCheckpointStore()
        await restored.save_snapshot(m.RunSnapshot.from_json(data))
        with closing(m.SQLiteApprovalStore(path)) as reviews:
            agent = build(reviews, restored)
            view = await agent.get_run_status(paused.run_id, session_id="demo")
            assert view.recovery_action == "AWAIT_APPROVAL" and not calls
            await reviews.decide(paused.approval_id, approved=True, reviewer="test")
            result = await agent.resume(paused.run_id, session_id="demo")
            assert calls == ["ticket"], result.explain()
            assert result.unwrap() == Ticket(receipt=7319)
            checked = result.output.receipt == 7319
            verify_scenario(
                RunReport.from_result(result, check_passed=checked),
                tool_order=("create_ticket",),
                tool_invocations=1,
                tool_failures=0,
                tool_rejected=0,
                max_model_turns=4,
                require_check=True,
            ).assert_passed()
            assert await restored.load_snapshot(paused.run_id) is None


def _enable_scenario():
    if os.getenv("MODUAGENT_RUN_LIVE_SCENARIOS") != "1":
        pytest.skip("set MODUAGENT_RUN_LIVE_SCENARIOS=1 to run approval scenarios")


def test_vllm_approved_tool_and_structured_receipt(tmp_path):
    _enable_scenario()
    asyncio.run(_reviewed_ticket(_vllm_client(), tmp_path))


def test_ollama_approved_tool_and_structured_receipt(tmp_path):
    _enable_scenario()
    asyncio.run(_reviewed_ticket(_ollama_client(), tmp_path))
