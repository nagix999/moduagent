"""Versioned, content-free counters for repeatable scenario comparisons."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields

from moduagent._version import __version__
from moduagent.messages import FinishReason
from moduagent.runtime.context import AgentResult


_COUNTERS = (
    "tool_failures",
    "tool_rejected",
    "tool_invocations",
    "tool_successes",
    "tool_requests",
)


@dataclass(frozen=True, slots=True)
class Comparison:
    baseline: str
    candidate: str
    changed: tuple[str, ...]
    model_turns_delta: int
    tool_calls_delta: int
    tokens_delta: int
    duration_seconds_delta: float

    @property
    def requires_review(self) -> bool:
        """Flag changed outcomes or increased counts. Timing is informational."""
        increases = (self.model_turns_delta, self.tool_calls_delta, self.tokens_delta)
        return bool(self.changed) or max(increases) > 0

    def to_json(self) -> str:
        return json.dumps(
            {**asdict(self), "requires_review": self.requires_review}, sort_keys=True
        )


@dataclass(frozen=True, slots=True)
class RunReport:
    version: str
    finish_reason: str
    recovery_action: str | None
    model_turns: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    duration_seconds: float
    tool_order: tuple[str, ...]
    check_passed: bool | None = None
    tool_success: tuple[bool, ...] | None = None
    tool_failures: int | None = None
    tool_rejected: int | None = None
    tool_invocations: int | None = None
    tool_successes: int | None = None
    tool_requests: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("missing version")
        if not isinstance(self.finish_reason, str) or self.finish_reason not in {
            reason.value for reason in FinishReason
        }:
            raise ValueError("invalid finish reason")
        if self.recovery_action is not None and not isinstance(
            self.recovery_action, str
        ):
            raise ValueError("invalid recovery action")
        if self.check_passed is not None and type(self.check_passed) is not bool:
            raise ValueError("invalid check outcome")
        if not isinstance(self.tool_order, tuple) or not all(
            isinstance(name, str) for name in self.tool_order
        ):
            raise ValueError("invalid tool order")
        if self.tool_success is not None and (
            not isinstance(self.tool_success, tuple)
            or not all(type(item) is bool for item in self.tool_success)
        ):
            raise ValueError("invalid tool outcomes")
        for count in (
            self.model_turns,
            self.tool_calls,
            self.input_tokens,
            self.output_tokens,
            self.total_tokens,
        ):
            if type(count) is not int or count < 0:
                raise ValueError("invalid counter")
        for key in _COUNTERS:
            value = getattr(self, key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("invalid tool counter")
        seconds = self.duration_seconds
        try:
            valid = type(seconds) in (int, float) and math.isfinite(seconds)
        except OverflowError:
            valid = False
        if not valid or seconds < 0:
            raise ValueError("invalid duration")

    @classmethod
    def from_result(
        cls,
        result: AgentResult,
        *,
        check_passed: bool | None = None,
        version: str = __version__,
    ) -> RunReport:
        counters = result.run_usage
        required = ("model_turns", "tool_calls", "duration_seconds")
        if any(key not in counters for key in required):
            raise ValueError("missing run counters")
        trace = result.tool_trace
        outcomes = tuple(item["success"] for item in trace if "success" in item)
        return cls(
            version,
            result.finish_reason.value,
            result.recovery_action,
            int(counters["model_turns"]),
            int(counters["tool_calls"]),
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.usage.total_tokens,
            float(counters["duration_seconds"]),
            tuple(t["tool_name"] for t in trace if "tool_name" in t),
            check_passed,
            outcomes if trace and len(outcomes) == len(trace) else None,
            **{key: counters.get(key) for key in _COUNTERS},
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> RunReport:
        data = json.loads(text)
        if isinstance(data, dict):
            for key in _COUNTERS:
                data.setdefault(key, None)
            outcomes = data.setdefault("tool_success", None)
            if isinstance(outcomes, list):
                data["tool_success"] = tuple(outcomes)
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("invalid report fields")
        if not isinstance(data["tool_order"], list):
            raise ValueError("invalid tool order")
        data["tool_order"] = tuple(data["tool_order"])
        return cls(**data)

    def compare(self, baseline: RunReport) -> Comparison:
        changed = tuple(
            key
            for key in (
                "finish_reason",
                "recovery_action",
                "tool_order",
                "tool_success",
                "check_passed",
            )
            if getattr(self, key) != getattr(baseline, key)
        )
        # Keep the detailed trace difference once when available. Compare
        # counts independently when the public stream omits tool traces.
        changed += tuple(
            key
            for key in _COUNTERS
            if getattr(self, key) != getattr(baseline, key)
            and not (
                "tool_success" in changed and key in ("tool_successes", "tool_failures")
            )
        )
        return Comparison(
            baseline.version,
            self.version,
            changed,
            self.model_turns - baseline.model_turns,
            self.tool_calls - baseline.tool_calls,
            self.total_tokens - baseline.total_tokens,
            self.duration_seconds - baseline.duration_seconds,
        )

    def assert_within(
        self, *, model_turns: int, tool_calls: int, total_tokens: int | None = None
    ) -> None:
        for name, limit in (
            ("model_turns", model_turns),
            ("tool_calls", tool_calls),
            ("total_tokens", total_tokens),
        ):
            if limit is None and name == "total_tokens":
                continue
            if type(limit) is not int or limit < 0:
                raise ValueError(f"invalid budget for {name}")
            if getattr(self, name) > limit:
                raise AssertionError(f"{name} exceeded budget {limit}")
