"""STA-328: run_records kernel hygiene (Inspector B1)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ecgpipeline.llm_cost import provider_total, with_provider_usd
from run_records.money import LEGACY_MONEY_FIELD, MONEY_FIELD, row_cost_usd, sum_row_cost_usd

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
ALLOWLIST_PATH = Path(__file__).resolve().parents[2] / "tests" / "package_layers_allowlist.json"


def test_run_records_imports_no_graph_building() -> None:
    package = SRC_ROOT / "run_records"
    offenders: list[str] = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("graph_building"):
                offenders.append(f"{path.relative_to(SRC_ROOT)}:{node.lineno}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("graph_building"):
                        offenders.append(f"{path.relative_to(SRC_ROOT)}:{node.lineno}")
    assert offenders == []


def test_legacy_usd_and_cost_usd_sum_the_same() -> None:
    legacy = {"usd": 0.1, "usd_source": "provider"}
    modern = {"cost_usd": 0.25, "usd_source": "provider"}
    mixed = [
        legacy,
        modern,
        {"usd": 0.05, "usd_source": "provider"},
        {"cost_usd": 0.15, "usd_source": "provider"},
    ]
    assert row_cost_usd(legacy) == pytest.approx(0.1)
    assert row_cost_usd(modern) == pytest.approx(0.25)
    assert sum_row_cost_usd(mixed) == pytest.approx(0.55)
    assert provider_total(mixed) == pytest.approx(0.55)


def test_new_writes_use_cost_usd() -> None:
    row: dict = {}
    with_provider_usd(row, 0.00123456)
    assert row[MONEY_FIELD] == pytest.approx(0.00123456)
    assert LEGACY_MONEY_FIELD not in row
    assert row["usd_source"] == "provider"


def test_layer_allowlist_shrank_for_run_records_log() -> None:
    raw = json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))
    assert ("run_records/log.py", "graph_building") not in {tuple(item) for item in raw["edges"]}
