"""AC19: no streaming chat call in src or a versioned agent package."""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOTS = (REPO / "src", REPO / "data")


def _python_files() -> list[Path]:
    found: list[Path] = []
    for root in ROOTS:
        for path in root.rglob("*.py"):
            text = str(path)
            if "archivized_runs" in text or "/__pycache__/" in text:
                continue
            if root.name == "data" and "_agents" not in text and "/graph_building/agents/" not in text:
                continue
            found.append(path)
    return found


def _hits(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rows: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "streaming":
            if isinstance(node.value, ast.Constant) and node.value.value is True:
                rows.append(f"{path}:{node.lineno}: streaming=True")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            name = node.func.attr
            if name in {"astream", "astream_events"}:
                rows.append(f"{path}:{node.lineno}: .{name}(")
        if isinstance(node, ast.keyword) and node.arg == "stream_mode":
            value = node.value
            if isinstance(value, ast.Constant) and value.value == "messages":
                rows.append(f"{path}:{node.lineno}: stream_mode='messages'")
    return rows


def test_no_streaming_chat_calls() -> None:
    hits = [row for path in _python_files() for row in _hits(path)]
    assert hits == []


def test_chat_openai_clients_are_not_streaming(monkeypatch) -> None:
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models

    monkeypatch.setenv("API_KEY", "scripted")
    with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
        client = chat_openai("diagnosis_matching", max_retries=0)
    assert client.streaming is False
