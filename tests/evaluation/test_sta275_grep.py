"""STA-275: no leftover per-signal sets / default_set / splits.json reads."""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TARGETS = [
    REPO / "src" / "evaluation",
    REPO / "src" / "app" / "evaluation_service.py",
    REPO / "src" / "app" / "evaluation_job.py",
    REPO / "apps" / "viewer" / "src" / "components" / "evaluation",
]
FORBIDDEN_IDENTIFIERS = {"default_set", "normalize_set"}
FORBIDDEN_TEXT = ("splits.json",)


def _python_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(root.rglob("*.py")) + sorted(root.rglob("*.ts")) + sorted(root.rglob("*.tsx"))


def test_no_code_reads_per_signal_sets_or_default_set() -> None:
    hits: list[str] = []
    for root in TARGETS:
        for path in _python_files(root):
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(REPO).as_posix()
            for needle in FORBIDDEN_TEXT:
                if needle in text:
                    hits.append(f"{rel}: {needle}")
            if path.suffix == ".py":
                tree = ast.parse(text, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name) and node.id in FORBIDDEN_IDENTIFIERS:
                        hits.append(f"{rel}:{node.lineno}: {node.id}")
                    if isinstance(node, ast.arg) and node.arg in FORBIDDEN_IDENTIFIERS:
                        hits.append(f"{rel}:{node.lineno}: {node.arg}")
                    if isinstance(node, ast.keyword) and node.arg in FORBIDDEN_IDENTIFIERS:
                        hits.append(f"{rel}:{node.lineno}: {node.arg}=")
            else:
                for ident in FORBIDDEN_IDENTIFIERS:
                    if ident in text:
                        hits.append(f"{rel}: {ident}")
    assert hits == []


def test_splits_module_imports_nothing_above_layer_1() -> None:
    src = REPO / "src" / "evaluation" / "splits.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert not (imported & {"app", "graph_building", "reasoning", "literature"})
