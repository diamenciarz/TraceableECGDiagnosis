"""Document STA-328 cost.jsonl reader audit (raw row vs aggregate)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

# Modules that may read raw cost.jsonl rows and must use row_cost_usd / provider_usd.
RAW_ROW_MODULES = (
    "graph_building/cost.py",
    "graph_building/run_metrics.py",
    "app/evaluation_cost.py",
    "ecgpipeline/llm_cost.py",
    "graph_building/workers.py",
    "mapping/lead.py",
    "app/evaluation_service.py",
    "literature/extractor/cost.py",
)


def _uses_row_cost_usd(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    return (
        "row_cost_usd" in text
        or "provider_usd" in text
        or "provider_total" in text
        or "load_cost_series" in text
    )


def test_raw_cost_modules_route_charges_through_kernel_helpers() -> None:
    missing: list[str] = []
    for rel in RAW_ROW_MODULES:
        path = SRC / rel
        assert path.is_file(), rel
        if not _uses_row_cost_usd(path):
            missing.append(rel)
    assert missing == []


def test_run_records_log_has_no_graph_building_import() -> None:
    path = SRC / "run_records" / "log.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("graph_building"):
            raise AssertionError(f"run_records/log.py still imports {node.module}")
