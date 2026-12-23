"""Content-free acceptance checks for repeatable runs."""

from __future__ import annotations

from moduagent.messages import FinishReason
from moduagent.testing.contracts import ContractReport, _report
from moduagent.testing.reports import RunReport


def verify_scenario(
    report: RunReport,
    *,
    finish_reason: str = "completed",
    recovery_action: str | None = None,
    tool_order: tuple[str, ...] | None = None,
    tool_invocations: int | None = None,
    tool_failures: int | None = None,
    tool_rejected: int | None = None,
    max_model_turns: int | None = None,
    require_check: bool = False,
) -> ContractReport:
    """Test absolute expectations. Missing requested evidence fails the check.

    Tool order is only verifiable with one trace entry per requested tool.
    Invocations include retries. Use the host's check for business outcomes.
    """
    if not isinstance(report, RunReport):
        raise TypeError("expected a RunReport")
    if type(require_check) is not bool:
        raise TypeError("require_check must be a boolean")
    if recovery_action is not None and (
        not isinstance(recovery_action, str) or not recovery_action.strip()
    ):
        raise ValueError("invalid recovery_action")
    checks = {
        "finish_reason": report.finish_reason == FinishReason(finish_reason).value,
        "recovery_action": report.recovery_action == recovery_action,
    }
    for name, expected in (
        ("tool_invocations", tool_invocations),
        ("tool_failures", tool_failures),
        ("tool_rejected", tool_rejected),
        ("max_model_turns", max_model_turns),
    ):
        if expected is None:
            continue
        if type(expected) is not int or expected < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
        if name == "max_model_turns":
            checks[name] = report.model_turns <= expected
        else:
            checks[name] = getattr(report, name) == expected
    if tool_order is not None:
        if not isinstance(tool_order, tuple) or not all(
            isinstance(name, str) and name.strip() for name in tool_order
        ):
            raise ValueError("expected a tuple of tool names")
        checks["tool_order"] = (
            report.tool_requests == len(report.tool_order)
            and report.tool_order == tool_order
        )
    if require_check:
        checks["check_passed"] = report.check_passed is True
    return _report(checks)
