import asyncio
from dataclasses import replace

import pytest

import moduagent as m
from examples.approved_scenario import run_scenario
from moduagent.testing import RunReport, ScriptedModel, ScriptedTool, verify_scenario


def sample(trace="summary"):
    agent = m.Agent.create(
        instructions="Check.",
        model=ScriptedModel(m.ToolCall("c", "inspect_data"), "done"),
        tools=[ScriptedTool("inspect_data", "private result")],
        tool_trace_mode=trace,
    )
    return RunReport.from_result(asyncio.run(agent.run("private request")))


@pytest.mark.parametrize("lost", [False, True])
def test_end_to_end_approval_restore_and_result(lost):
    report = asyncio.run(run_scenario(lost_reply=lost))
    assert report.check_passed
    assert report.tool_invocations == report.tool_requests == 2
    assert report.tool_successes == (1 if lost else 2)
    assert report.recovery_action == ("RECONCILE" if lost else None)
    assert "stock=" not in report.to_json()
    assert "R42" not in report.to_json()


def test_same_unsuccessful_outcome_is_not_acceptance():
    report = replace(sample(), finish_reason="error", recovery_action="STOP")
    assert not report.compare(report).requires_review
    result = verify_scenario(report)
    assert result.failed == ("finish_reason", "recovery_action")
    with pytest.raises(AssertionError):
        result.assert_passed()


def test_requested_order_requires_complete_trace():
    report = sample()
    verify_scenario(
        report,
        tool_order=("inspect_data",),
        tool_invocations=1,
        tool_failures=0,
        tool_rejected=0,
        max_model_turns=2,
    ).assert_passed(require_all=True)
    for incomplete in (
        sample("off"),
        replace(report, tool_requests=2),
        replace(report, tool_requests=None),
    ):
        result = verify_scenario(incomplete, tool_order=incomplete.tool_order)
        assert result.failed == ("tool_order",)
    check = verify_scenario(
        replace(report, tool_failures=None),
        tool_failures=0,
        max_model_turns=1,
        require_check=True,
    )
    assert check.failed == ("tool_failures", "max_model_turns", "check_passed")
    assert "private" not in repr(check)


@pytest.mark.parametrize(
    "options",
    [
        {"max_model_turns": -1},
        {"tool_invocations": True},
        {"finish_reason": "unknown"},
        {"recovery_action": ""},
        {"tool_order": "name"},
        {"tool_order": ("",)},
        {"require_check": "yes"},
    ],
)
def test_invalid_expectations_are_not_silently_ignored(options):
    with pytest.raises((ValueError, TypeError)):
        verify_scenario(sample(), **options)
