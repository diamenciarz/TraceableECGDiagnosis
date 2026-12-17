import json
from pathlib import Path

import pytest

from ecgpipeline.jsonl import read_jsonl_dicts


def test_read_jsonl_dicts_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('\n{"a": 1}\n\n{"b": 2}\n', encoding="utf-8")
    assert read_jsonl_dicts(path) == [{"a": 1}, {"b": 2}]


def test_read_jsonl_dicts_skips_broken_json(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"ok": true}\nnot json\n{"also": 1}\n', encoding="utf-8")
    assert read_jsonl_dicts(path) == [{"ok": True}, {"also": 1}]


def test_read_jsonl_dicts_skips_non_dict_rows(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('[1, 2]\n{"x": 1}\n"hello"\n', encoding="utf-8")
    assert read_jsonl_dicts(path) == [{"x": 1}]


def test_read_jsonl_dicts_missing_file(tmp_path: Path) -> None:
    assert read_jsonl_dicts(tmp_path / "missing.jsonl") == []


def test_read_jsonl_dicts_unreadable_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n', encoding="utf-8")

    real_read_text = Path.read_text

    def deny_read(self: Path, *args: object, **kwargs: object) -> str:
        if self == path:
            raise OSError("denied")
        return real_read_text(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", deny_read)
    assert read_jsonl_dicts(path) == []
