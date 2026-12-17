"""STA-291 guard: no delineator-name gate outside the allowlist.

Expert fiducial keys must follow every delineator that replays label.json. A
literal ``== "GroundTruthLudb"`` gate silently skips the ones the other name
covers, so gates import ``GROUND_TRUTH_DELINEATORS`` instead.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
NAMES = {"ground_truth", "GroundTruthLudb"}
CONSTANT_NAME = "GROUND_TRUTH_STRATEGY"

# (file relative to src, function, number of hits). 9 entries, 10 hits.
ALLOWED: dict[tuple[str, str], int] = {
    # Seven name mappings.
    ("app/evaluation_job.py", "evaluation_delineator_strategy"): 1,
    ("app/evaluation_job.py", "runtime_delineation_strategy"): 1,
    ("symptom_detection/delineation_runtime.py", "resolve_strategy_name"): 1,
    ("delineation/openecg_pin.py", "current_identity"): 1,
    ("delineation/openecg_pin.py", "require_verified"): 1,
    ("app/case_session.py", "CaseSession._delineation_for_scope"): 1,
    ("app/analysis_job.py", "_strategy_name"): 1,
    # Picks the reference arm. Every es2 GT manifest says GroundTruthLudb.
    ("evaluation/arm_agreement.py", "compare_selected_arms"): 2,
    ("evaluation/delineation_experiments.py", "_instantiate_delineator"): 1,
}


def _is_target(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value in NAMES
    if isinstance(node, ast.Name):
        return node.id == CONSTANT_NAME
    if isinstance(node, ast.Attribute):
        return node.attr == CONSTANT_NAME
    if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
        return any(_is_target(item) for item in node.elts)
    return False


class _Walker(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.hits: Counter[str] = Counter()

    def _scoped(self, node: ast.AST, name: str) -> None:
        self.stack.append(name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scoped(node, node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scoped(node, node.name)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_Compare(self, node: ast.Compare) -> None:
        operands = [node.left, *node.comparators]
        membership_of_literal = (
            len(node.ops) == 1
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and isinstance(node.left, ast.Constant)
        )
        if not membership_of_literal and any(_is_target(item) for item in operands):
            self.hits[".".join(self.stack) or "<module>"] += 1
        self.generic_visit(node)


def find_gates(files: dict[str, str]) -> Counter[tuple[str, str]]:
    found: Counter[tuple[str, str]] = Counter()
    for rel, text in files.items():
        walker = _Walker()
        walker.visit(ast.parse(text))
        for scope, count in walker.hits.items():
            found[(rel, scope)] += count
    return found


def _tracked_sources() -> dict[str, str]:
    return {
        path.relative_to(SRC).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(SRC.rglob("*.py"))
    }


def _violations(files: dict[str, str]) -> list[str]:
    found = find_gates(files)
    problems = []
    for key in sorted(set(found) | set(ALLOWED)):
        if found.get(key, 0) != ALLOWED.get(key, 0):
            problems.append(f"{key}: found {found.get(key, 0)}, allowed {ALLOWED.get(key, 0)}")
    return problems


def test_guard_passes_on_the_tree() -> None:
    assert _violations(_tracked_sources()) == []
    assert len(ALLOWED) == 9 and sum(ALLOWED.values()) == 10


def _planted(rel: str, extra: str) -> dict[str, str]:
    files = _tracked_sources()
    files[rel] = files.get(rel, "") + "\n" + extra
    return files


def test_planted_gates_fail() -> None:
    cases = [
        ("evaluation/setup.py", 'def gate(s):\n    return s == "ground_truth"\n'),
        ("evaluation/setup.py", 'def gate(s):\n    return s == "GroundTruthLudb"\n'),
        ("evaluation/setup.py", 'def gate(s):\n    return s in ("GroundTruthLudb", "x")\n'),
        ("evaluation/setup.py", 'def gate(s):\n    return s not in {"ground_truth"}\n'),
        ("evaluation/arm_agreement.py", 'def compare_selected_arms(s):\n    return s == "GroundTruthLudb"\n'),
        ("app/analysis_job.py", 'def _strategy_name(s):\n    return s == "ground_truth"\n'),
    ]
    for rel, text in cases:
        assert _violations(_planted(rel, text)), (rel, text)


def test_literal_on_the_left_of_in_is_not_flagged() -> None:
    assert _violations(_planted("evaluation/setup.py", 'def has(raw):\n    return "ground_truth" in raw\n')) == []


def test_stale_entry_fails() -> None:
    files = _tracked_sources()
    text = files["delineation/openecg_pin.py"]
    assert 'name == "ground_truth"' in text
    files["delineation/openecg_pin.py"] = text.replace('name == "ground_truth"', 'name == "other"')
    assert _violations(files)


def test_guard_fails_on_the_pre_change_gates() -> None:
    """The five literal gates STA-291 replaced would each be flagged."""
    gates = {
        "symptom_detection/delineation_cache.py": 'def f(strategy):\n    return str(strategy or "") == "ground_truth"\n',
        "evaluation/setup.py": 'def g(strategy):\n    return strategy == "ground_truth"\n',
        "evaluation/plan.py": 'def h(strategy):\n    return strategy != "ground_truth"\n',
        "app/evaluation_job.py": 'def i(s):\n    return s in {"GroundTruthLudb", "ground_truth"}\n',
    }
    for rel, text in gates.items():
        assert _violations(_planted(rel, text)), rel
