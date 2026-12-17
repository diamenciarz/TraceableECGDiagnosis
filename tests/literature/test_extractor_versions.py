import json
from pathlib import Path

import pytest

from literature.extractor import versions as version_ops
from literature.packages import version_dirs


def _package(root: Path, name: str, versions: list[str]) -> Path:
    package = root / name
    package.mkdir(parents=True)
    (package / "original.pdf").write_bytes(b"%PDF-1.4 dummy")
    for version in versions:
        path = package / "generated_documents" / version
        path.mkdir(parents=True)
        (path / "note.txt").write_text(version, encoding="utf-8")
    return package


def _run(runs: Path, run_id: str, *, file_name: str, version: str, agent: str = "V9") -> Path:
    run_dir = runs / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "agent_name": agent,
                "document_overview": [{"file_name": file_name, "version": version}],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")
    return run_dir


def test_rename_appends_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(version_ops, "RUNS_DIR", tmp_path / "runs")
    package = _package(tmp_path, "Demo", ["V1", "V2"])
    assert version_ops.rename_version(package, "V2", "draft") == "V2_draft"
    names = [path.name for path in version_dirs(package)]
    assert names == ["V1", "V2_draft"]


def test_rename_and_delete_blocked_when_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(version_ops, "RUNS_DIR", runs)
    package = _package(tmp_path, "Demo", ["V1", "V2"])
    _run(runs, "run_20260910_025458", file_name="Demo", version="V1", agent="V5")
    with pytest.raises(PermissionError, match="used by 1 graphs"):
        version_ops.rename_version(package, "V1", "locked")
    with pytest.raises(PermissionError, match="copy this version instead"):
        version_ops.delete_version(package, "V1")
    assert (package / "generated_documents" / "V1").is_dir()


def test_create_empty_and_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(version_ops, "RUNS_DIR", tmp_path / "runs")
    package = _package(tmp_path, "Demo", ["V1"])
    empty = version_ops.create_version(package, mode="empty")
    assert empty == "V2"
    assert (package / "generated_documents" / "V2" / "source.docx").is_file()
    assert not (package / "generated_documents" / "V2" / "raw_source.docx").is_file()
    copied = version_ops.create_version(package, mode="copy", copy_from="V1")
    assert copied == "V3"
    assert (package / "generated_documents" / "V3" / "note.txt").read_text(encoding="utf-8") == "V1"
    named = version_ops.create_version(package, mode="copy", copy_from="V1", dest_name="V5 gold")
    assert named == "V5_gold"
    assert (package / "generated_documents" / "V5_gold" / "note.txt").read_text(encoding="utf-8") == "V1"
    with pytest.raises(ValueError, match="V5 or V5_label"):
        version_ops.create_version(package, mode="copy", copy_from="V1", dest_name="draft")
    with pytest.raises(FileExistsError, match="V3 already exists"):
        version_ops.create_version(package, mode="copy", copy_from="V1", dest_name="V3")


def test_delete_free_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(version_ops, "RUNS_DIR", tmp_path / "runs")
    package = _package(tmp_path, "Demo", ["V1", "V2"])
    version_ops.delete_version(package, "V2")
    assert [path.name for path in version_dirs(package)] == ["V1"]
