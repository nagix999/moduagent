"""Compare public calls to the reviewed baseline. See docs/compatibility.md."""

import inspect
import json
from copy import deepcopy
from pathlib import Path

import pytest

import moduagent as m
import moduagent.execution as execution
import moduagent.options as options
import moduagent.testing as testing

BASELINE = Path(__file__).with_name("public_api.json")


def _signature(fn):
    """Ignore annotation spelling and normalize the release-dependent default."""
    signature = inspect.signature(fn)
    params = []
    for param in signature.parameters.values():
        if param.name == "version" and param.default == m.__version__:
            param = param.replace(default="<current version>")
        params.append(param.replace(annotation=inspect.Parameter.empty))
    signature = signature.replace(
        parameters=params, return_annotation=inspect.Signature.empty
    )
    if inspect.isasyncgenfunction(fn):
        return f"async iterator {signature}"
    if inspect.iscoroutinefunction(fn):
        return f"async {signature}"
    return str(signature)


def _members(cls):
    surface = {}
    for base in reversed(cls.__mro__):
        for name in inspect.get_annotations(base):
            if not name.startswith("_"):
                surface[name] = "attribute"
        for name, value in vars(base).items():
            if name.startswith("_"):
                continue
            if isinstance(value, property):
                surface[name] = "property"
            elif inspect.isfunction(value) or isinstance(
                value, (classmethod, staticmethod)
            ):
                surface[name] = _signature(getattr(cls, name))
    return surface


def _surface():
    constructors = {
        "AgentConfig": m.AgentConfig,
        "RunLimits": m.RunLimits,
        "RetryConfig": m.RetryConfig,
        "ExecutionPolicy": m.ExecutionPolicy,
        "ApprovalPolicy": m.ApprovalPolicy,
        "ApprovalRequest": m.ApprovalRequest,
        "ToolCall": m.ToolCall,
        "ToolCalledExactlyOnce": m.ToolCalledExactlyOnce,
        "ResultValidator": m.ResultValidator,
        "BatchUsage": m.BatchUsage,
        "options.ObservabilityConfig": options.ObservabilityConfig,
        "options.PersistenceConfig": options.PersistenceConfig,
        "tool": m.tool,
        "function_tool": m.function_tool,
        "check_tool_outcomes": m.check_tool_outcomes,
        "testing.RunReport": testing.RunReport,
        "testing.verify_scenario": testing.verify_scenario,
        "testing.preflight": testing.preflight,
        "testing.verify_model": testing.verify_model,
        "testing.verify_engine": testing.verify_engine,
        "testing.verify_store": testing.verify_store,
        "testing.verify_tool": testing.verify_tool,
    }
    protocols = {
        "ModelClient": m.ModelClient,
        "Tool": m.Tool,
        "ToolAuthorizer": m.ToolAuthorizer,
        "ApprovalStore": m.ApprovalStore,
        "CheckpointStore": m.CheckpointStore,
        "SnapshotStore": m.SnapshotStore,
        "ConversationStore": m.ConversationStore,
        "EventSink": m.EventSink,
        "OutputCodec": m.OutputCodec,
        "execution.ExecutionEngine": execution.ExecutionEngine,
        "execution.EngineStateCodec": execution.EngineStateCodec,
        "execution.ExecutionServices": execution.ExecutionServices,
    }
    enums = (
        m.FinishReason,
        m.RunStatus,
        m.ToolOutcome,
        m.ToolErrorType,
        m.ToolRecoveryAction,
        m.EventVisibility,
        m.EventType,
    )
    return {
        "exports": {
            module.__name__: sorted(module.__all__)
            for module in (m, testing, execution)
        },
        "calls": {name: _signature(fn) for name, fn in constructors.items()},
        "members": {
            "Agent": _members(m.Agent),
            "AgentResult": _members(m.AgentResult),
            "RunStatusView": _members(m.RunStatusView),
            "BatchUsage": _members(m.BatchUsage),
            "testing.RunReport": _members(testing.RunReport),
        },
        "extensions": {name: _members(cls) for name, cls in protocols.items()},
        "values": {
            enum.__name__: {key: item.value for key, item in enum.__members__.items()}
            for enum in enums
        },
        "wire": {
            "snapshot": m.SNAPSHOT_SCHEMA_VERSION,
            "event": m.EVENT_SCHEMA_VERSION,
        },
    }


@pytest.mark.parametrize(
    "section", ["exports", "calls", "members", "extensions", "values", "wire"]
)
def test_reviewed_api(section):
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert _surface()[section] == baseline[section]


@pytest.mark.parametrize("module", [m, testing, execution])
def test_advertised_imports_resolve(module):
    for name in module.__all__:
        getattr(module, name)


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
def test_supported_checkpoint_envelopes_are_read_without_rewriting(version):
    if version < 4:
        raw = {"version": version, "run_id": "r", "session_id": "s"}
    else:
        raw = m.RunCheckpoint(run_id="r", session_id="s", messages=()).to_dict()
        if version == 4:
            raw = {
                key: raw[key]
                for key in (
                    "run_id",
                    "session_id",
                    "runtime_version",
                    "agent_fingerprint",
                    "engine",
                    "common_state",
                    "finalization_markers",
                    "created_at",
                    "updated_at",
                )
            }
            raw.update(version=4, schema_version=4)
    original = deepcopy(raw)
    loaded = m.RunCheckpoint.from_dict(raw)
    assert raw == original
    assert loaded.run_id == "r" and loaded.session_id == "s"
    assert loaded.migrated_from_schema_version == (version if version < 5 else None)
    assert loaded.to_dict()["schema_version"] == 5


def test_unknown_checkpoint_envelope_fails_without_rewriting():
    raw = m.RunCheckpoint(run_id="r", session_id="s", messages=()).to_dict()
    raw.update(version=6, schema_version=6)
    original = deepcopy(raw)
    with pytest.raises(m.StateMigrationError):
        m.RunCheckpoint.from_dict(raw)
    assert raw == original


if __name__ == "__main__":
    print(json.dumps(_surface(), indent=2, sort_keys=True))
