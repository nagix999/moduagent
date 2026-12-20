"""Check explicit imports without executing the modules under test."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import pytest


PACKAGE = Path(__file__).resolve().parents[1] / "moduagent"

# The application entry points assemble concrete implementations.
_API = {"moduagent", "moduagent.agent", "moduagent.composition", "moduagent.cli"}
_COORDINATION = {
    "moduagent.runtime",
    "moduagent.runtime.runtime",  # historical import path
    "moduagent.runtime.coordinator",
    "moduagent.runtime._support",
}
_WIRING = {"moduagent.runtime.services", "moduagent.runtime._lifecycle"}
_RUN_POLICIES = {
    "moduagent.runtime._identity",
    "moduagent.runtime._delegation",
    "moduagent.runtime._failures",
}
_SHARED_RUNTIME = {
    "moduagent.runtime.context",
    "moduagent.runtime.events",
    "moduagent.runtime.metadata",
    "moduagent.runtime.model_guard",
}


def _inside(name: str, package: str) -> bool:
    return name == package or name.startswith(package + ".")


def _engine(name: str) -> str | None:
    """Each public engine subtree owns its implementation and state."""
    if not name.startswith("moduagent.execution."):
        return None
    family = name.removeprefix("moduagent.execution.").split(".", 1)[0]
    if family in {"base", "state", "registry"} or family.startswith("_"):
        return None
    return family


def _boundary(source: str, target: str) -> str | None:
    """Return a repair hint for a disallowed dependency, including local imports."""

    if source in _API:
        return None
    if target in _API:
        return "Import the defining module instead of the application facade."
    if target in _COORDINATION and source not in _COORDINATION:
        return "Pass run data or a callback down from the coordinator."
    if target in _WIRING and source not in _COORDINATION | _WIRING:
        return "Depend on ExecutionServices or inject the specific service."
    if source in _RUN_POLICIES and _inside(target, "moduagent.runtime._services"):
        return "Keep run policies independent of per-run service implementations."
    if _inside(target, "moduagent.runtime") and target not in _SHARED_RUNTIME:
        if not _inside(source, "moduagent.runtime") or source in _SHARED_RUNTIME:
            return "Use shared run contracts instead of runtime implementations."

    # The execution package re-exports concrete engines. The compatibility
    # constructor also selects a default engine for direct AgentRuntime users.
    if source not in {"moduagent.execution", "moduagent.runtime._support"}:
        if target == "moduagent.execution":
            return "Import execution contracts from execution.base or execution.state."
        engine = _engine(target)
        if engine is not None and _engine(source) != engine:
            return "Keep engine implementations independent. Extract shared logic."
    return None


@dataclass(frozen=True)
class Import:
    source: str
    target: str
    path: Path
    line: int
    deferred: bool

    def describe(self) -> str:
        return f"{self.path.as_posix()}:{self.line}  {self.source} -> {self.target}"


class ImportVisitor(ast.NodeVisitor):
    def __init__(self, source: str, path: Path, modules: set[str]) -> None:
        self.source = source
        self.path = path
        self.package = ".".join(path.parent.parts)
        self.modules = modules
        self.imports: list[Import] = []
        self.deferred = False
        self.type_guards = {"TYPE_CHECKING", "typing.TYPE_CHECKING"}

    def visit_If(self, node: ast.If) -> None:
        test = node.test
        negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        if negated:
            test = test.operand
        if ast.unparse(test) in self.type_guards:
            active = node.body if negated else node.orelse
            for child in active:
                self.visit(child)
        else:
            self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        previous = self.deferred
        self.deferred = True
        self.generic_visit(node)
        self.deferred = previous

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            if item.name == "typing" and item.asname:
                self.type_guards.add(f"{item.asname}.TYPE_CHECKING")
            self._add(item.name, item.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = resolve_name("." * node.level + (node.module or ""), self.package)
        for item in node.names:
            if base == "typing" and item.name == "TYPE_CHECKING" and item.asname:
                self.type_guards.add(item.asname)
            # "from . import sibling" can reference a module, while a class
            # imported from a package depends on its public __init__.py.
            child = f"{base}.{item.name}"
            self._add(child if child in self.modules else base, item.lineno)

    def _add(self, target: str, line: int) -> None:
        if target in self.modules:
            self.imports.append(
                Import(self.source, target, self.path, line, self.deferred)
            )


def _scan(root: Path) -> list[Import]:
    paths = {}
    for file in sorted(root.rglob("*.py")):
        path = file.relative_to(root.parent)
        module = ".".join(path.with_suffix("").parts).removesuffix(".__init__")
        paths[module] = path
    modules = set(paths)
    imports = []
    for source, path in paths.items():
        visitor = ImportVisitor(source, path, modules)
        tree = ast.parse((root.parent / path).read_bytes(), filename=str(path))
        visitor.visit(tree)
        imports.extend(visitor.imports)
    return imports


def _cycle(imports: list[Import]) -> list[Import]:
    graph = TopologicalSorter()
    edges = {}
    for item in imports:
        edge = item.source, item.target
        if edge not in edges:
            edges[edge] = item
            graph.add(*edge)
    try:
        graph.prepare()
    except CycleError as error:
        # TopologicalSorter reports predecessor order, opposite to imports.
        path = error.args[1][::-1]
        return [edges[pair] for pair in zip(path, path[1:])]
    return []


@pytest.fixture(scope="module")
def imports() -> list[Import]:
    result = _scan(PACKAGE)
    assert result, f"No internal imports found under {PACKAGE}"
    return result


def test_dependency_direction(imports: list[Import]) -> None:
    violations = [
        f"{item.describe()}\n  {hint}"
        for item in imports
        if (hint := _boundary(item.source, item.target))
    ]
    if violations:
        pytest.fail("Architecture violations:\n" + "\n".join(violations), pytrace=False)


def test_module_imports_are_acyclic(imports: list[Import]) -> None:
    cycle = _cycle([item for item in imports if not item.deferred])
    assert not cycle, "Import cycle:\n" + "\n".join(item.describe() for item in cycle)


def test_core_has_no_cycles_through_local_imports(imports: list[Import]) -> None:
    def core(name: str) -> bool:
        packages = ("moduagent.runtime", "moduagent.execution")
        return any(_inside(name, package) for package in packages)

    edges = [item for item in imports if core(item.source) and core(item.target)]
    cycle = _cycle(edges)
    assert not cycle, "Core cycle:\n" + "\n".join(item.describe() for item in cycle)


@pytest.mark.parametrize(
    "source, target",
    [
        ("runtime._identity", "agent"),
        ("runtime._identity", "runtime._services.models"),
        ("runtime._delegation", "runtime.coordinator"),
        ("runtime._failures", "runtime.services"),
        ("runtime._services.models", "runtime._lifecycle"),
        ("execution.standard", "runtime._services.tools"),
        ("execution.planning.engine", "execution.standard"),
        ("execution.base", "execution.planning.state"),
        ("runtime.coordinator", "execution.experimental"),
        ("decision.standard", "runtime"),
    ],
)
def test_reverse_dependencies_are_rejected(source: str, target: str) -> None:
    assert _boundary(f"moduagent.{source}", f"moduagent.{target}") is not None


def test_new_engine_needs_no_rule_change() -> None:
    engine = "moduagent.execution.experimental.engine"
    for target in (
        "execution.experimental.state",
        "execution.base",
        "execution._model_turn",
        "runtime.context",
        "runtime.events",
    ):
        assert _boundary(engine, f"moduagent.{target}") is None
    assert _boundary("moduagent.execution", engine) is None


def test_local_imports_and_type_only_branches(tmp_path: Path) -> None:
    package = tmp_path / "moduagent"
    runtime = package / "runtime"
    runtime.mkdir(parents=True)
    (package / "__init__.py").touch()
    (runtime / "__init__.py").write_text("from .context import RunContext\n")
    (runtime / "context.py").write_text(
        "import typing as t\n"
        "from typing import TYPE_CHECKING as TC\n"
        "if t.TYPE_CHECKING:\n"
        "    from .coordinator import AgentRuntime\n"
        "if not TC:\n"
        "    def load():\n"
        "        from . import coordinator as other\n"
        "else:\n"
        "    import moduagent\n"
    )
    (runtime / "coordinator.py").write_text("import moduagent.runtime as runtime\n")

    imports = _scan(package)
    assert len(imports) == 3
    assert not _cycle([item for item in imports if not item.deferred])
    cycle = _cycle(imports)
    assert len(cycle) == 3
    (deferred,) = [item for item in cycle if item.deferred]
    assert _boundary(deferred.source, deferred.target)
    assert "moduagent/runtime/context.py:7" in deferred.describe()
    assert deferred.source == "moduagent.runtime.context"
    assert deferred.target == "moduagent.runtime.coordinator"
