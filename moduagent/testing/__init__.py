"""Testing and diagnostics for ModuAgent applications."""

from moduagent.testing.checks import Finding, preflight
from moduagent.testing.contracts import (
    ContractReport,
    verify_engine,
    verify_model,
    verify_store,
    verify_tool,
)
from moduagent.testing.doubles import EventRecorder, ScriptedModel, ScriptedTool
from moduagent.testing.reports import Comparison, RunReport
from moduagent.testing.scenarios import verify_scenario

__all__ = [
    "Comparison",
    "ContractReport",
    "EventRecorder",
    "Finding",
    "RunReport",
    "ScriptedModel",
    "ScriptedTool",
    "preflight",
    "verify_engine",
    "verify_model",
    "verify_scenario",
    "verify_store",
    "verify_tool",
]
