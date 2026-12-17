"""C6 and C7: every paid path is on the seam, and catalogue prices cache for 10 minutes."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"

# Every chat_openai( call under src, including the definition's own name is excluded.
PAID_CHAT_PATHS = frozenset({
    "src/app/diagnosis_matcher.py",
    "src/app/mapping_service.py",
    "src/app/reasoning_judge.py",
    "src/app/reasoning_service.py",
    "src/graph_building/finding_check.py",
    "src/graph_building/load_agents.py",
    "src/graph_building/section_index.py",
    "src/literature/extractor/agent.py",
    "src/literature/extractor/page_media.py",
    "src/reasoning/context_tabs.py",
})


def _chat_call_files() -> set[str]:
    found: set[str] = set()
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = ""
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name == "chat_openai" and path.name != "llm_settings.py":
                found.add(str(path.relative_to(REPO)))
            if name in {"embed_documents", "embed_query"} and "section_index.py" in path.name:
                found.add(str(path.relative_to(REPO)))
    return found


def _calls_name(path: Path, owner: str, callee: str) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != owner:
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                func = child.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                if name == callee:
                    return True
    return False


def test_c6_paid_paths_are_listed_and_unscoped_calls_are_refused(monkeypatch, tmp_path: Path) -> None:
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import UnscopedPaidCall, job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from reasoning.context_tabs import _llm_for_builtin

    found = _chat_call_files()
    assert found == PAID_CHAT_PATHS
    assert _calls_name(SRC / "reasoning/context_tabs.py", "_llm_for_builtin", "scope_each_call")

    monkeypatch.setenv("API_KEY", "scripted")
    prices = {
        "fetched_at": "2026-01-01T00:00:00+00:00",
        "openai/gpt-test": {
            "p_in": 0.0,
            "p_out": 0.0005,
            "max_completion_tokens": 1000,
            "fetched_at": "2026-01-01T00:00:00+00:00",
            "reasoning": None,
            "max_tokens_affects_reasoning": False,
        },
    }
    sent: list[str] = []

    def factory(sync: bool):
        import openai

        module = None
        for name in ("httpx2", "httpx"):
            candidate = __import__(name)
            if issubclass(openai.DefaultHttpxClient, candidate.Client):
                module = candidate
                break
        assert module is not None

        def handler(request):
            sent.append(request.url.path)
            return module.Response(500, json={"error": {"message": "stop"}})

        return module.MockTransport(handler)

    with override_use_case_models({"diagnosis_matching": "openai/gpt-test", "diagnosis_reasoning": "openai/gpt-test"}):
        with job_budget(2, run_path=tmp_path, prices=prices):
            with override_transport(factory):
                with pytest.raises(UnscopedPaidCall, match="unscoped paid call"):
                    chat_openai("diagnosis_matching", max_retries=0).invoke([HumanMessage(content="hi")])
                assert sent == []
                scoped = _llm_for_builtin()
                with pytest.raises(Exception):
                    scoped.invoke([HumanMessage(content="hi")])
                assert sent, "context tabs did not reach the seam"


def test_c7_catalogue_cache_keeps_fetched_at_for_ten_minutes(monkeypatch) -> None:
    import app.evaluation_cost as cost
    from app.evaluation_cost import freeze_prices

    calls = {"n": 0}

    def fetch(url: str) -> dict:
        calls["n"] += 1
        return {
            "data": [
                {
                    "id": "openai/gpt-test",
                    "name": "openai/gpt-test",
                    "pricing": {"prompt": "0.0000002", "completion": "0.0000002"},
                    "architecture": {"output_modalities": ["text"]},
                    "top_provider": {"max_completion_tokens": 1000},
                }
            ]
        }

    clock = {"now": 1_000_000.0}
    monkeypatch.setattr(cost.time, "time", lambda: clock["now"])
    monkeypatch.setenv("API_KEY", "scripted")
    cost._PRICE_CACHE.clear()
    first = freeze_prices(["openai/gpt-test"], fetch=fetch)
    second = freeze_prices(["openai/gpt-test"], fetch=fetch)
    assert calls["n"] == 1
    assert first["fetched_at"] == second["fetched_at"]
    assert first["openai/gpt-test"]["fetched_at"] == first["fetched_at"]
    clock["now"] += 601
    third = freeze_prices(["openai/gpt-test"], fetch=fetch)
    assert calls["n"] == 2
    assert third["fetched_at"] != first["fetched_at"]
    cost._PRICE_CACHE.clear()


def test_c7_missing_key_does_not_fetch(monkeypatch) -> None:
    import app.evaluation_cost as cost
    from app.evaluation_cost import freeze_prices

    calls = {"n": 0}
    monkeypatch.delenv("API_KEY", raising=False)
    cost._PRICE_CACHE.clear()
    snapshot = freeze_prices(["openai/gpt-test"], fetch=lambda url: calls.__setitem__("n", calls["n"] + 1) or {})
    assert calls["n"] == 0
    assert snapshot["openai/gpt-test"] == "unavailable"
    assert snapshot["fetched_at"]
