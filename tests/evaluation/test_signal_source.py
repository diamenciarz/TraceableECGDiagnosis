"""STA-276: pipeline steps must not open signal.npy; layer-check counts stay put."""

from __future__ import annotations

import ast
import json
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
ALLOWLIST_PATH = Path(__file__).resolve().parents[2] / "tests" / "package_layers_allowlist.json"

# ADR-0001 counts at the STA-270 allow-list (must not go up).
_MAX_EDGES = 77
_MAX_PRIVATE = 72

PIPELINE_STEP_FILES = (
    "app/signal_service.py",
    "app/patient_assignment.py",
    "app/analysis_job.py",
    "app/evaluation_service.py",
    "reasoning/seed.py",
    "reasoning/rerun.py",
    "symptom_detection/signal_eval.py",
)
ALLOWED_OPENERS = frozenset(
    {
        "app/signal_sources.py",
        "evaluation/datasets.py",
    }
)


def _call_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_bytesio(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    return _call_name(node.func) == "BytesIO"


def _np_load_lines(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _call_name(node.func) != "load":
            continue
        func = node.func
        owner = ""
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            owner = func.value.id
        if owner not in {"np", "numpy"}:
            continue
        if node.args and _is_bytesio(node.args[0]):
            continue
        lines.append(node.lineno)
    return lines


def test_pipeline_steps_do_not_open_signal_npy():
    for rel in ALLOWED_OPENERS:
        path = SRC_ROOT / rel
        assert path.is_file(), rel
        assert _np_load_lines(path), f"{rel} should be a signal.npy opener"
    offenders: list[str] = []
    for rel in PIPELINE_STEP_FILES:
        path = SRC_ROOT / rel
        assert path.is_file(), rel
        for line in _np_load_lines(path):
            offenders.append(f"{rel}:{line}")
    assert offenders == []


def test_layer_allowlist_counts_do_not_increase():
    raw = json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))
    assert len(raw["edges"]) <= _MAX_EDGES
    assert len(raw["private_imports"]) <= _MAX_PRIVATE
