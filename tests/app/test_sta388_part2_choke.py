"""STA-388 part 2: session fields are replaced in one choke point."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

GUARDED = {
    "patient_values",
    "value_provenance",
    "labs",
    "value_drafts",
    "lab_drafts",
    "case",
    "_last_evaluation",
    "graph",
    "out_of_date",
    "out_of_date_changes",
    "deferred_items",
    # STA-428: the typed layer, its disk bookkeeping and the run link change only here too.
    "typed",
    "_typed_meta",
    "reasoning_run_id",
}
MUTATIONS = {"append", "extend", "update", "clear", "pop", "setdefault"}
EXEMPT = {"_commit_session_change", "__init__"}
ROOT = Path(__file__).resolve().parents[2]


def _self_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def _scan_file(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: list[str] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.function = ""

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            previous = self.function
            self.function = node.name
            self.generic_visit(node)
            self.function = previous

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Assign(self, node: ast.Assign) -> None:
            for target in node.targets:
                self._assignment(target, node.lineno)
            self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if node.target is not None:
                self._assignment(node.target, node.lineno)
            self.generic_visit(node)

        def visit_AugAssign(self, node: ast.AugAssign) -> None:
            self._assignment(node.target, node.lineno)
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            func = node.func
            if isinstance(func, ast.Attribute):
                name = _self_name(func.value)
                if name in GUARDED and func.attr in MUTATIONS:
                    hits.append(f"{path.name}:{node.lineno} {name}.{func.attr}()")
                if func.attr in {"__setitem__", "__setattr__"} and name in GUARDED:
                    hits.append(f"{path.name}:{node.lineno} {name}.{func.attr}()")
            if isinstance(func, ast.Name) and func.id == "setattr" and len(node.args) >= 2:
                if isinstance(node.args[1], ast.Constant) and node.args[1].value in GUARDED:
                    hits.append(f"{path.name}:{node.lineno} setattr {node.args[1].value}")
            self.generic_visit(node)

        def _assignment(self, target: ast.AST, lineno: int) -> None:
            name = _self_name(target)
            if name in GUARDED and self.function not in EXEMPT:
                hits.append(f"{path.name}:{lineno} assigns {name} in {self.function}")
            if isinstance(target, ast.Subscript):
                container = _self_name(target.value)
                if container in GUARDED:
                    hits.append(f"{path.name}:{lineno} {container}[key] =")
            if isinstance(target, ast.Attribute) and target.attr == "__dict__":
                hits.append(f"{path.name}:{lineno} __dict__ write")

    Visitor().visit(tree)
    return hits


def test_choke_point_scan_flags_assignment_and_in_place_mutation() -> None:
    hits = _scan_file(ROOT / "src" / "app" / "case_session.py")
    assert hits == []


def test_no_reasoning_state_symbol_remains() -> None:
    offenders: list[str] = []
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "reasoning_state" in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_commit_replaces_the_mapping_it_is_given(tmp_path: Path) -> None:
    from app.case_session import CaseSession

    session = CaseSession(
        "p",
        "uploaded:p/ecg",
        "tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
    )
    values = {"age": 70}
    session._commit_session_change({"patient_values": values})
    values["age"] = 71
    values.clear()
    assert session.patient_values == {"age": 70}


def test_scan_catches_an_in_place_mutation(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(
        "class Box:\n"
        "    def tweak(self):\n"
        "        self.labs.append(1)\n"
        "        self.patient_values['age'] = 1\n"
        "        self.value_drafts.update({'a': 1})\n"
        "        self.lab_drafts.extend([2])\n"
        "        self.deferred_items.clear()\n"
        "        setattr(self, 'case', {})\n",
        encoding="utf-8",
    )
    hits = _scan_file(sample)
    assert len(hits) == 6
    assert any("append" in hit for hit in hits)
    assert any("[key]" in hit for hit in hits)
    assert any("update" in hit for hit in hits)
    assert any("extend" in hit for hit in hits)
    assert any("clear" in hit for hit in hits)
    assert any("setattr" in hit for hit in hits)
