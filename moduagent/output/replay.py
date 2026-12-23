"""Persist only the normalized response fields a deterministic codec needs."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from moduagent.errors import OutputValidationError, StateMigrationError
from moduagent.messages import Message, Usage
from moduagent.models import ModelResponse
from moduagent.output.codecs import (
    OutputCodec,
    PydanticOutputCodec,
    StepResultCodec,
    TextOutputCodec,
)

REPLAY_KEY = "_moduagent_output_replay"
_SUPPORTED = ("finish_reason", "token_counts")


def _encode(output: Any) -> str:
    if isinstance(output, str):
        return output
    if hasattr(output, "model_dump_json"):
        return output.model_dump_json(round_trip=True, by_alias=True)
    # Response codecs can return (text, response metadata...).
    if isinstance(output, tuple) and output and isinstance(output[0], str):
        return output[0]
    if output is not None and not isinstance(
        output, (bool, int, float, list, dict, tuple)
    ):
        # Opaque objects are available on AgentResult only.
        return ""
    return json.dumps(
        output, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def public_encoder(codec: OutputCodec) -> Callable[[Any], str] | None:
    if type(codec) is TextOutputCodec:
        return None
    return getattr(codec, "encode_public", None) or _encode


def public_response(
    response: ModelResponse, output: Any, encoder: Callable[[Any], str] | None = None
) -> ModelResponse:
    """Publish exactly the structured data the application accepted."""
    try:
        content = (encoder or _encode)(output)
        if not isinstance(content, str):
            raise TypeError
    except Exception:
        raise OutputValidationError("cannot serialize structured output") from None
    return replace(response, message=replace(response.message, content=content))


def verify_structured_replay(
    output: Any, content: str, encoder: Callable[[Any], str] | None = None
) -> None:
    """A second decode must preserve all public fields, including defaults."""
    try:
        actual = (encoder or _encode)(output)
    except Exception:
        actual = None
    if actual is None or actual != content:
        raise StateMigrationError("structured answer changed during replay")


def replay_fields(codec: OutputCodec) -> tuple[str, ...] | None:
    """Unknown codecs, including subclasses overriding decode, must opt in."""
    if type(codec) in (TextOutputCodec, PydanticOutputCodec, StepResultCodec):
        return ()
    if (
        isinstance(codec, PydanticOutputCodec)
        and type(codec).decode is PydanticOutputCodec.decode
        and not hasattr(codec, "encode_public")
    ):
        return ()
    fields = getattr(codec, "replay_fields", None)
    if not isinstance(fields, tuple) or any(k not in _SUPPORTED for k in fields):
        return None
    return tuple(key for key in _SUPPORTED if key in fields)


def capture_fields(response: ModelResponse, fields: tuple[str, ...]) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if "finish_reason" in fields:
        extra["finish_reason"] = response.finish_reason
    if "token_counts" in fields:
        usage = response.usage
        extra["token_counts"] = [
            usage.input_tokens,
            usage.output_tokens,
            usage.total_tokens,
        ]
    return extra


def restore_response(
    content: str, fields: tuple[str, ...] | None, extra: Any
) -> ModelResponse:
    """Refuse to guess missing fields in old or incompatible snapshots."""
    if fields is None or not isinstance(extra, Mapping) or set(extra) != set(fields):
        raise StateMigrationError("checkpoint cannot restore the output codec inputs")
    reason = extra.get("finish_reason")
    if reason is not None and not isinstance(reason, str):
        raise StateMigrationError("invalid output finish reason")
    counts = extra.get("token_counts", (0, 0, 0))
    if (
        not isinstance(counts, (tuple, list))
        or len(counts) != 3
        or any(type(n) is not int or n < 0 for n in counts)
    ):
        raise StateMigrationError("invalid output token counts")
    return ModelResponse(
        Message.assistant(content), usage=Usage(*counts), finish_reason=reason
    )
