"""Local checks of the resolved Agent configuration. No external calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Finding:
    code: str
    message: str


def preflight(agent: Any) -> tuple[Finding, ...]:
    """Report operational risks without invoking models, tools or approval hooks."""
    spec = agent.inspect()
    limits = spec.limits
    output = spec.output_contract
    contract = output.get("result_contract", {})
    policy = contract.get("policy", {})
    review = policy.get("approval")
    findings = []
    if any(t.side_effect_level is None for t in spec.tools):
        findings.append(
            Finding("unknown_effects", "Classify the side effects of each tool.")
        )
    writes = {t.name for t in spec.tools if t.side_effect_level == "write"}
    if writes and (
        review is None or (review["tools"] and writes.difference(review["tools"]))
    ):
        findings.append(
            Finding("unreviewed_write", "Check which writes require prior approval.")
        )
    if review and not policy.get("resume_context") and len(spec.tools) > 1:
        findings.append(
            Finding(
                "ephemeral_results",
                "Check whether a later turn needs tool results from before approval.",
            )
        )
    required = contract.get("tools_exactly_once", ())
    if len(required) > limits.max_tool_calls or (
        limits.max_tool_calls == 0 and (writes or (review and spec.tools))
    ):
        findings.append(
            Finding("tool_budget", "Allow for required or reviewed calls.")
        )
    if spec.execution_profile.kind in {"standard", "plan"}:
        needs_tools = bool(required or writes or (review and spec.tools))
        minimum = 1 + int(output["staged_finalization"]) + int(needs_tools)
        if (
            needs_tools
            and spec.execution_profile.kind == "standard"
            and limits.max_steps < 2
        ):
            findings.append(
                Finding("step_budget", "Allow a follow-up step after tool execution.")
            )
        if spec.execution_profile.kind == "plan":
            minimum += 1  # initial planner turn
        if limits.max_model_turns < minimum:
            findings.append(
                Finding("turn_budget", "Allow enough turns to produce a final answer.")
            )
    if spec.stream_policy.get("tool_trace_mode") == "arguments":
        findings.append(
            Finding("argument_trace", "Check access to traces containing arguments.")
        )
    persistence = spec.persistence_policy
    leased = persistence.get("lease_ttl_seconds")
    if leased and not persistence.get("serialize_sessions"):
        findings.append(
            Finding(
                "concurrent_session",
                "Run leases alone allow separate runs to share a session. "
                "Serialize access when conversation order matters.",
            )
        )
    return tuple(findings)
