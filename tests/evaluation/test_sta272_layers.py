"""STA-272 layer contract: plan and scoring stay in layer 1."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
ABOVE = {"app", "graph_building", "reasoning", "literature"}


def _imported_packages(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".", 1)[0])
    return names


def test_evaluation_does_not_read_active_kb() -> None:
    from tests.test_package_layers import evaluation_active_kb_violations

    assert evaluation_active_kb_violations() == []


def test_plan_and_scoring_import_nothing_above_layer_1() -> None:
    for rel in ("evaluation/plan.py", "evaluation/scoring.py"):
        imported = _imported_packages(SRC / rel)
        assert not (imported & ABOVE), f"{rel} imports {imported & ABOVE}"


def test_registered_agent_versions_list_files_on_disk() -> None:
    from app.evaluation_agents import load_agent_versions
    from ecgpipeline.paths import REPO_ROOT

    registry = load_agent_versions()
    for agent, versions in registry.items():
        if not isinstance(versions, dict):
            continue
        for version, row in versions.items():
            files = row.get("files") if isinstance(row, dict) else None
            assert isinstance(files, list) and files, f"{agent} {version} has no files"
            for rel in files:
                assert (REPO_ROOT / rel).is_file(), f"{agent} {version}: missing {rel}"
