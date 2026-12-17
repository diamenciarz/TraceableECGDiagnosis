"""Reconcile the job ledger with the step records by ``call_id``.

The job ledger is ``<job>/cost.jsonl``. The per-agent detail is every ``model_call``
in ``work/steps/*/record.jsonl`` under the given directories (there is no per-agent
cost file). A call is reconciled when its ``call_id`` is in both. Usage::

    python -m tests.helpers.ledger_reconcile <job_dir> <work_dir> [<work_dir> ...]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


def _rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def work_record_files(work_dirs: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for root in work_dirs:
        root = Path(root)
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(path for path in root.rglob("record.jsonl") if path.parent.parent.name == "steps"))
    return files


@dataclass
class Reconciliation:
    ledger_calls: int = 0
    work_calls: int = 0
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    unkeyed_work_rows: int = 0

    @property
    def clean(self) -> bool:
        return not (self.missing or self.extra or self.duplicates)

    def report(self) -> str:
        return (
            f"ledger_calls={self.ledger_calls} work_calls={self.work_calls} "
            f"missing={len(self.missing)} extra={len(self.extra)} "
            f"duplicates={len(self.duplicates)} unkeyed_work_rows={self.unkeyed_work_rows}"
        )


def reconcile(job_dir: Path, work_dirs: Iterable[Path]) -> Reconciliation:
    """``missing``: in a work file, not in the ledger. ``extra``: in the ledger only.

    Retry rows (``kind: retry``) and rows without a ``call_id`` (gate rows for
    failed attempts and embeddings) are not calls and are not compared.
    """
    ledger_path = Path(job_dir) / "cost.jsonl"
    ledger_rows = _rows(ledger_path) if ledger_path.is_file() else []
    ledger_ids = Counter(
        str(row["call_id"])
        for row in ledger_rows
        if row.get("call_id") and row.get("kind") != "retry"
    )
    work_ids: Counter[str] = Counter()
    unkeyed = 0
    for path in work_record_files(work_dirs):
        for row in _rows(path):
            if row.get("kind") != "model_call":
                continue
            call_id = str(row.get("call_id") or "")
            if call_id:
                work_ids[call_id] += 1
            else:
                unkeyed += 1
    return Reconciliation(
        ledger_calls=len(ledger_ids),
        work_calls=len(work_ids),
        missing=sorted(set(work_ids) - set(ledger_ids)),
        extra=sorted(set(ledger_ids) - set(work_ids)),
        duplicates=sorted(key for key, count in ledger_ids.items() if count > 1),
        unkeyed_work_rows=unkeyed,
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        print("usage: ledger_reconcile <job_dir> <work_dir> [<work_dir> ...]")
        return 2
    result = reconcile(Path(args[0]), [Path(item) for item in args[1:]])
    print(result.report())
    return 0 if result.clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
