"""Every file replace goes through ecgpipeline.atomic_io (per-path lock, unique temp, Windows retry).

A raw ``os.replace`` / ``Path.replace`` / ``rename`` of a temp file is how WinError 5 came back
(workers/index.json on 2026-11-05). Directory moves are listed below with their reason.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"

RAW = re.compile(
    r"os\.replace\(|os\.rename\(|\b(?:tmp|temp\w*|temporary)\.(?:replace|rename)\(|\.with_suffix\([\"']\.[\w.]*tmp[\"']\)"
)

# file -> why a raw move is fine there
ALLOWED = {
    "ecgpipeline/atomic_io.py": "the one place that calls os.replace",
    "evaluation/dataset_import.py": "moves an extracted dataset directory once at import",
    "evaluation/dataset_migration.py": "publishes a validated dataset directory once at migration",
    "app/patients.py": "renames a recording folder when the user renames it (case-only rename via a temp folder)",
    "graph_building/section_index.py": "swaps a whole BM25 index directory (KB build only)",
    "app/tree_delete.py": "renames a run or session tree into .trash on the same volume",
}


def test_no_raw_replace_outside_atomic_io() -> None:
    offenders = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in ALLOWED:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if RAW.search(line):
                offenders.append(f"{rel}:{number}: {line.strip()}")
    assert not offenders, "route these through ecgpipeline.atomic_io:\n" + "\n".join(offenders)


def test_shared_text_writer_uses_unique_temp_names(tmp_path: Path, monkeypatch) -> None:
    import os

    from ecgpipeline import atomic_io

    seen: list[str] = []
    real = os.replace

    def spy(src, dst):
        seen.append(Path(src).name)
        return real(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", spy)
    target = tmp_path / "workers" / "index.json"
    atomic_io.replace_text(target, "{}\n")
    atomic_io.replace_text(target, "{}\n")
    assert len(set(seen)) == 2 and all(name.startswith("index.json.") and name.endswith(".tmp") for name in seen)


def test_worker_index_write_failure_is_non_fatal(tmp_path: Path, monkeypatch) -> None:
    from ecgpipeline import atomic_io
    from reasoning import worker_log

    def denied(src, dst):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(atomic_io.os, "replace", denied)
    monkeypatch.setattr(atomic_io, "_REPLACE_WAIT_S", 0.0)
    worker_log._save_index(tmp_path, {"workers": {}})
    assert not list((tmp_path).rglob("*.tmp"))
