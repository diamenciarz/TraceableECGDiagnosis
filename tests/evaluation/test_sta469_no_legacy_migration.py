"""STA-469 AC5: the legacy job-ledger migration is gone from src, tests and docs."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Built in two halves so this file does not name them itself.
NAMES = ("migrate_legacy" + "_job_ledgers", "_delete_legacy" + "_cost")
SUFFIXES = {".py", ".md", ".txt", ".json", ".toml", ".yml", ".yaml"}


def _hits(name: str) -> list[str]:
    found: list[str] = []
    for top in ("src", "tests", "docs"):
        for path in sorted((ROOT / top).rglob("*")):
            if not path.is_file() or path.suffix not in SUFFIXES or "__pycache__" in path.parts:
                continue
            if "fixtures" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if name in text:
                found.append(str(path.relative_to(ROOT)))
    return found


def test_legacy_ledger_migration_is_not_referenced_anywhere() -> None:
    for name in NAMES:
        assert _hits(name) == [], name


def test_job_start_and_startup_do_not_import_a_migration() -> None:
    import app.evaluation_job as job

    for name in NAMES:
        assert not hasattr(job, name)
