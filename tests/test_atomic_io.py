from pathlib import Path

import pytest

from ecgpipeline.atomic_io import append_text, replace_text


def test_replace_text_replaces_and_leaves_no_temp(tmp_path: Path):
    path = tmp_path / "notes.json"
    replace_text(path, '{"a": 1}\n')
    replace_text(path, '{"a": 2}\n')
    assert path.read_text(encoding="utf-8") == '{"a": 2}\n'
    assert list(tmp_path.glob("*.tmp")) == []


def test_replace_text_keeps_destination_when_replace_is_denied(tmp_path: Path, monkeypatch):
    path = tmp_path / "memory.json"
    path.write_text('{"ok": true}\n', encoding="utf-8")

    def deny(src, dst):
        raise PermissionError("busy")

    monkeypatch.setattr("ecgpipeline.atomic_io._REPLACE_ATTEMPTS", 1)
    monkeypatch.setattr("ecgpipeline.atomic_io.os.replace", deny)
    with pytest.raises(PermissionError):
        replace_text(path, '{"ok": false}\n')
    assert path.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert not path.with_name("memory.json.tmp").exists()


def test_append_text_writes_one_whole_line(tmp_path: Path):
    path = tmp_path / "execution_log.jsonl"
    append_text(path, "keep")
    append_text(path, "next\n")
    assert path.read_text(encoding="utf-8") == "keep\nnext\n"
