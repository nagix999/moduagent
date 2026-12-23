"""Application-owned adapter checks with explicit opt-in for external I/O."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from moduagent.messages import Message, MessageRole
from moduagent.models import ModelCapabilities, ModelChunk, ModelRequest, ModelResponse
from moduagent.persistence.checkpoint import RunCheckpoint
from moduagent.persistence.conversation import append_capability
from moduagent.tools.base import ToolSchema


@dataclass(frozen=True, slots=True)
class ContractReport:
    """Only names of checks are retained, including on adapter exceptions."""

    passed: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.failed

    def assert_passed(self, *, require_all: bool = False) -> None:
        failures = self.failed + (self.skipped if require_all else ())
        if failures:
            raise AssertionError("unverified checks: " + ", ".join(failures))


def _methods(target: object, *names: str) -> bool:
    try:
        return all(callable(getattr(target, name, None)) for name in names)
    except Exception:
        return False


def _report(checks: Mapping[str, bool], skipped=()) -> ContractReport:
    return ContractReport(
        tuple(k for k, passed in checks.items() if passed),
        tuple(k for k, passed in checks.items() if not passed),
        tuple(skipped),
    )


def _expect(condition: bool) -> None:
    if not condition:
        raise ValueError("adapter contract mismatch")


def _valid_response(response: Any) -> bool:
    return (
        isinstance(response, ModelResponse)
        and response.message.role is MessageRole.ASSISTANT
        and (response.finish_reason or "").lower()
        not in {"length", "max_tokens", "timeout"}
    )


async def _probe(model: Any, name: str) -> None:
    request = ModelRequest(messages=(Message.user("Reply with OK."),))
    if name == "streaming":
        text = []
        final = None
        source = model.stream(request)
        try:
            async for chunk in source:
                _expect(isinstance(chunk, ModelChunk) and final is None)
                text.append(chunk.delta)
                final = chunk.response
        finally:
            close = getattr(source, "aclose", None)
            if close is not None:
                await close()
        _expect(_valid_response(final) and bool("".join(text).strip()))
        _expect(final.message.content == "".join(text))
        return
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    if name == "tool_calling":
        request = ModelRequest(
            messages=(Message.user("Call probe once with ok=true."),),
            tools=(ToolSchema("probe", "Check input.", schema),),
        )
    if name == "structured_output":
        request = ModelRequest(
            messages=(Message.user('Return {"ok":true} as JSON.'),),
            output_schema=schema,
        )
    response = await model.complete(request)
    _expect(_valid_response(response))
    if name == "tool_calling":
        _expect(len(response.tool_calls) == 1)
        call = response.tool_calls[0]
        _expect(bool(call.id) and call.name == "probe")
        payload = dict(call.arguments)
    elif name == "structured_output":
        payload = json.loads(response.message.content)
    else:
        _expect(bool((response.message.content or "").strip()))
        return
    _expect(
        isinstance(payload, dict) and set(payload) == {"ok"} and payload["ok"] is True
    )


async def verify_model(
    model: Any,
    *,
    check_streaming: bool = False,
    check_tool_calling: bool = False,
    check_structured_output: bool = False,
    live: bool = False,
    timeout: float = 30,
) -> ContractReport:
    """Check declarations offline. live=True sends one request per enabled check."""
    if type(live) is not bool or type(timeout) not in (int, float):
        raise TypeError("expected a boolean live flag and a numeric timeout")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    for enabled in (check_streaming, check_tool_calling, check_structured_output):
        if type(enabled) is not bool:
            raise TypeError("check flags must be boolean")
    try:
        caps = model.capabilities
    except Exception:
        caps = None
    checks = {"capabilities": isinstance(caps, ModelCapabilities)}
    skipped = []
    for name, enabled in (
        ("chat", True),
        ("streaming", check_streaming),
        ("tool_calling", check_tool_calling),
        ("structured_output", check_structured_output),
    ):
        if not enabled:
            continue
        method = "stream" if name == "streaming" else "complete"
        checks[name] = (
            checks["capabilities"]
            and getattr(caps, name, False) is True
            and _methods(model, method)
        )
        if not live or not checks[name]:
            skipped.append("probe_" + name)
            continue
        try:
            await asyncio.wait_for(_probe(model, name), timeout)
        except Exception:
            checks["probe_" + name] = False
        else:
            checks["probe_" + name] = True
    return _report(checks, skipped)


def verify_tool(
    tool: Any, *, sample: Mapping[str, Any] | None = None
) -> ContractReport:
    """Optionally run input validation. Never invoke the tool itself."""
    checks = {"tool_methods": _methods(tool, "invoke", "validate_arguments")}
    try:
        schema = tool.schema
        _expect(isinstance(schema, ToolSchema) and schema.name == tool.name)
        _expect(isinstance(schema.name, str) and bool(schema.name.strip()))
        json.dumps(schema.to_dict(), allow_nan=False)
    except Exception:
        checks["tool_schema"] = False
    else:
        checks["tool_schema"] = True
    if sample is None:
        return _report(checks, ("validate_sample",))
    try:
        values = tool.validate_arguments(json.loads(json.dumps(dict(sample))))
        checks["validate_sample"] = isinstance(values, Mapping)
    except Exception:
        checks["validate_sample"] = False
    return _report(checks)


def verify_engine(engine: Any, *, sample_state: Any) -> ContractReport:
    """Test an engine's state codec through a JSON round trip, without execution."""
    checks = {
        "engine_methods": _methods(
            engine, "initialize", "execute", "validate_resume", "migrate_state"
        )
    }
    try:
        codec = engine.state_codec
        checks["identity"] = bool(
            engine.engine_id
            and engine.engine_id == codec.engine_id
            and engine.state_version == codec.state_version
            and type(codec.state_version) is int
            and codec.state_version > 0
        )
        encoded = engine.encode_state(sample_state)
        _expect(isinstance(encoded, Mapping))
        raw = json.dumps(dict(encoded), allow_nan=False, sort_keys=True)
        decoded = engine.decode_state(json.loads(raw))
        checks["round_trip"] = raw == json.dumps(
            dict(engine.encode_state(decoded)), allow_nan=False, sort_keys=True
        )
    except Exception:
        checks["round_trip"] = False
    return _report(checks)


async def _conversation_probe(store: Any, key: str, once: bool) -> None:
    messages = [Message.user("probe")]
    _expect(await store.load(key) == [])
    try:
        if once:
            token = uuid4().hex
            _expect(await store.append_once(key, token, messages) is True)
            _expect(await store.append_once(key, token, messages) is False)
        else:
            await store.append(key, messages)
        _expect(await store.load(key) == [Message.user("probe")])
    finally:
        await store.clear(key)
    _expect(await store.load(key) == [])


async def _checkpoint_probe(store: Any, key: str) -> None:
    snapshot = RunCheckpoint(
        run_id=key, session_id=key, messages=(Message.user("probe"),)
    ).to_snapshot()
    _expect(await store.load_snapshot(key) is None)
    expected = snapshot.to_dict()
    try:
        await store.save_snapshot(snapshot)
        restored = await store.load_snapshot(key)
        _expect(restored.to_dict() == expected)
    finally:
        await store.delete(key)
    _expect(await store.load_snapshot(key) is None)


async def verify_store(
    store: Any,
    *,
    kind: str,
    exercise: bool = False,
    require_idempotent_append: bool = False,
) -> ContractReport:
    """Exercise only disposable stores. Writes can evict unrelated records."""
    if type(exercise) is not bool:
        raise TypeError("exercise must be a boolean")
    if type(require_idempotent_append) is not bool:
        raise TypeError("require_idempotent_append must be a boolean")
    if kind == "checkpoint":
        if require_idempotent_append:
            raise ValueError("idempotent append applies only to conversation stores")
        checks = {
            "snapshot_methods": _methods(
                store, "load_snapshot", "save_snapshot", "delete"
            )
        }
        once = False
    elif kind == "conversation":
        checks = {"conversation_methods": _methods(store, "load", "append", "clear")}
        try:
            support = append_capability(store)
            once = support.usable
            if support.required or require_idempotent_append:
                checks["append_once"] = support.available
            if require_idempotent_append:
                checks["explicit_idempotent_append"] = support.explicit
        except Exception:
            checks["append_once"] = False
            once = False
    else:
        raise ValueError("kind must be conversation or checkpoint")
    if not exercise or not all(checks.values()):
        return _report(checks, ("round_trip",))
    key = "probe-" + uuid4().hex
    try:
        if kind == "checkpoint":
            await _checkpoint_probe(store, key)
        else:
            await _conversation_probe(store, key, once)
    except Exception:
        checks["round_trip"] = False
    else:
        checks["round_trip"] = True
    return _report(checks)
