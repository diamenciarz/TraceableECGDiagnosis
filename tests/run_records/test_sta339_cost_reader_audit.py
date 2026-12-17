"""STA-339: cost.jsonl readers that used ``role`` must fall back via ``cost_row_role``."""

from __future__ import annotations

from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

# Modules that read actor tags on cost rows (not chat message ``role``).
COST_ROW_ROLE_READERS = (
    "run_records/workers_log.py",
    "graph_building/run_metrics.py",
    "reasoning/turn_loop.py",
    "graph_building/cost.py",
    "run_records/reader.py",
)


def _uses_cost_row_role(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    return "cost_row_role" in text


def test_cost_row_role_readers_are_audited() -> None:
    missing: list[str] = []
    for rel in COST_ROW_ROLE_READERS:
        path = SRC / rel
        assert path.is_file(), rel
        if not _uses_cost_row_role(path):
            missing.append(rel)
    assert missing == []
