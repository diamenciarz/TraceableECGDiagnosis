"""Diagnosis matcher: the model is mocked. No network and no API key in output."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.diagnosis_matcher import MatchBook, invoke_diagnosis_matcher, run_diagnosis_matcher
from app.main import app
from graph_building.GraphBuilder import GraphBuilder
from graph_building.paths import RUN_DIR
from tests.graph_building.span_factory import SyntheticSections, quotes

client = TestClient(app)
S1 = "ECG_Emergency_Decision_Making/V1/1"


def _gb() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_section_record_lookup(SyntheticSections().lookup)
    return graph


def _pair() -> tuple[GraphBuilder, GraphBuilder]:
    left = _gb()
    right = _gb()
    left.define_diagnosis_node("STEMI", "stemi text", [S1], quote=quotes(left, {S1: "STEMI quote"}))
    left.define_diagnosis_node("type_1_MI", "type one text", [S1], quote=quotes(left, {S1: "type one quote"}))
    left.define_diagnosis_node("RCA_occlusion", "rca text", [S1], quote=quotes(left, {S1: "rca quote"}))
    right.define_diagnosis_node("STEMI", "stemi text", [S1], quote=quotes(right, {S1: "STEMI quote"}))
    right.define_diagnosis_node("MI_type_1", "mi type text", [S1], quote=quotes(right, {S1: "mi type quote"}))
    right.define_diagnosis_node("LBBB", "lbbb text", [S1], quote=quotes(right, {S1: "lbbb quote"}))
    return left, right


def test_record_match_rejects_a_reused_diagnosis():
    book = MatchBook(["a1", "a2"], ["b1", "b2"])
    assert json.loads(book.record("pair", "a1", "b1", "same")) == {"ok": True}
    reused = json.loads(book.record("pair", "a1", "b2", "other"))
    assert reused["ok"] is False
    assert "Already paired: a1" in reused["error"]
    other_side = json.loads(book.record("pair", "a2", "b1", "other"))
    assert other_side["ok"] is False
    assert "Already paired: b1" in other_side["error"]
    assert json.loads(book.record("unmatch", "a2", "", "")) == {"ok": True}
    decided = json.loads(book.record("pair", "a2", "b2", "later"))
    assert decided["ok"] is False
    assert "Already decided: a2" in decided["error"]
    decisions = book.decisions()
    assert decisions["pairs"] == [{"a": "a1", "b": "b1", "reason": "same"}]
    assert decisions["unmatched_a"] == ["a2"]
    assert decisions["unmatched_b"] == ["b2"]


def test_invoke_uses_diagnosis_matching_and_rejects_reuse(monkeypatch: pytest.MonkeyPatch):
    scripted = _Scripted()
    seen: dict[str, object] = {}

    def fake_chat(use_case: str, **kwargs):
        seen["chat"] = (use_case, kwargs)
        return scripted

    def fake_connection(use_case: str):
        assert use_case == "diagnosis_matching"
        return SimpleNamespace(openrouter=True, api_key="not-printed", model="test")

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", fake_chat)
    monkeypatch.setattr("ecgpipeline.llm_settings.connection_for", fake_connection)
    book = MatchBook(["a1", "a2"], ["b1", "b2"])
    from app.diagnosis_matcher import _record_tool

    tool = _record_tool(book)
    invoke_diagnosis_matcher("prompt", tool, max_rounds=4)
    assert seen["chat"][0] == "diagnosis_matching"
    assert seen["chat"][1]["timeout"] == 120
    assert seen["chat"][1]["max_retries"] == 2
    assert book.decisions()["pairs"] == [{"a": "a1", "b": "b1", "reason": "same"}]
    assert book.decisions()["unmatched_a"] == ["a2"]
    feedback = scripted.messages[-1][-1].content
    assert "Already paired: a1" in feedback
    assert "not-printed" not in feedback
    assert tool.name == "record_match"


def test_missing_api_key_does_not_call_the_model(monkeypatch: pytest.MonkeyPatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("model should not be called")

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", boom)
    monkeypatch.setattr(
        "ecgpipeline.llm_settings.connection_for",
        lambda _use_case: SimpleNamespace(openrouter=True, api_key=""),
    )
    with pytest.raises(RuntimeError, match="Set API_KEY before matching diagnoses"):
        invoke_diagnosis_matcher("prompt", object())


def test_prompt_is_general_and_orders_weaker_pairs_later(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}

    def fake_invoke(prompt: str, record_tool, max_rounds: int = 4, done=None):
        captured["prompt"] = prompt
        captured["rounds"] = max_rounds
        record_tool.invoke(
            {
                "action": "pair",
                "diagnosis_a": "RCA_occlusion",
                "diagnosis_b": "MI_type_1",
                "reason": "switched",
            }
        )

    monkeypatch.setattr("app.diagnosis_matcher.invoke_diagnosis_matcher", fake_invoke)
    left, right = _pair()
    decisions = run_diagnosis_matcher(left.G, right.G)
    prompt = str(captured["prompt"])
    instructions, _lists = prompt.split("Proposed pairs, best first:", 1)
    assert "Pairs further down the list are weaker." in instructions
    assert "which to switch, and which to cut" in instructions
    assert "ECG_Emergency_Decision_Making" not in prompt
    assert "STEMI" not in prompt
    assert prompt.index("type_1_MI") < prompt.index("RCA_occlusion")
    assert "type one text" in prompt
    assert "type one quote" in prompt
    assert "rca quote" in prompt
    assert decisions["pairs"] == [{"a": "RCA_occlusion", "b": "MI_type_1", "reason": "switched"}]
    assert "type_1_MI" in decisions["unmatched_a"]
    assert "LBBB" in decisions["unmatched_b"]
    assert int(captured["rounds"]) >= 4


def test_exact_only_does_not_call_the_model(monkeypatch: pytest.MonkeyPatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("model should not be called")

    monkeypatch.setattr("app.diagnosis_matcher.invoke_diagnosis_matcher", boom)
    left = _gb()
    right = _gb()
    left.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(left, {S1: "STEMI"}))
    right.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(right, {S1: "STEMI"}))
    decisions = run_diagnosis_matcher(left.G, right.G)
    assert decisions == {"pairs": [], "unmatched_a": [], "unmatched_b": []}


def test_cache_is_keyed_by_both_paths_and_replaced(tmp_path, monkeypatch: pytest.MonkeyPatch):
    from app import diagnosis_match_cache as cache

    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "diagnosis_match_cache")
    monkeypatch.setattr("app.kb_identity.DELETED_HASHES_PATH", tmp_path / "deleted_kb_hashes.json")
    first = {"pairs": [{"a": "a", "b": "b", "reason": "one"}], "unmatched_a": ["x"], "unmatched_b": []}
    cache.save_match_cache("run_a/Graph.graphml", "run_b/Graph.graphml", first)
    loaded = cache.load_match_cache("run_a/Graph.graphml", "run_b/Graph.graphml")
    assert loaded["pairs"][0]["reason"] == "one"
    assert cache.load_match_cache("run_b/Graph.graphml", "run_a/Graph.graphml") is None
    cache.save_match_cache(
        "run_a/Graph.graphml",
        "run_b/Graph.graphml",
        {"pairs": [{"a": "a", "b": "b", "reason": "two"}], "unmatched_a": [], "unmatched_b": []},
    )
    assert cache.load_match_cache("./run_a/Graph.graphml", "run_b/Graph.graphml")["pairs"][0]["reason"] == "two"
    files = list((tmp_path / "diagnosis_match_cache").glob("*.json"))
    assert len(files) == 1


def test_compare_match_endpoint_saves_decisions_and_hides_model_errors(tmp_path, monkeypatch: pytest.MonkeyPatch):
    from app import diagnosis_match_cache as cache

    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "diagnosis_match_cache")
    run_a = RUN_DIR / "_test_match_a"
    run_b = RUN_DIR / "_test_match_b"
    run_a.mkdir(parents=True, exist_ok=True)
    run_b.mkdir(parents=True, exist_ok=True)
    left = GraphBuilder()
    right = GraphBuilder()
    left.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(left, {S1: "STEMI"}), Name="STEMI")
    left.define_diagnosis_node("type_1_MI", "type one", [S1], quote=quotes(left, {S1: "type"}), Name="Type 1 MI")
    right.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(right, {S1: "STEMI"}), Name="STEMI")
    right.define_diagnosis_node("MI_type_1", "mi type", [S1], quote=quotes(right, {S1: "mi"}), Name="MI Type 1")
    from graph_building.run_state import RunState, discard_run_state, persist_run

    for folder, builder in ((run_a, left), (run_b, right)):
        state = RunState.load(folder)
        state.attach_graph(builder)
        persist_run(folder)
        discard_run_state(folder)
    calls = {"n": 0, "reason": "same condition"}

    def fake_invoke(prompt: str, record_tool, max_rounds: int = 4, done=None):
        calls["n"] += 1
        record_tool.invoke(
            {
                "action": "pair",
                "diagnosis_a": "type_1_MI",
                "diagnosis_b": "MI_type_1",
                "reason": calls["reason"],
            }
        )

    monkeypatch.setattr("app.diagnosis_matcher.invoke_diagnosis_matcher", fake_invoke)
    paths = {"path_a": "_test_match_a/Graph.graphml", "path_b": "_test_match_b/Graph.graphml"}
    try:
        before = client.post("/api/builder/compare", json=paths)
        assert before.status_code == 200
        assert before.json()["diagnoses"]["decisions_applied"] is False
        assert before.json()["diagnoses"]["counts"]["n_candidate"] == 1
        assert calls["n"] == 0

        matched = client.post("/api/builder/compare/match", json={**paths, "cost_limit_usd": 2})
        assert matched.status_code == 200
        body = matched.json()
        assert body["diagnoses"]["decisions_applied"] is True
        assert body["diagnoses"]["llm_matches"][0]["reason"] == "same condition"
        assert body["summary"]["diagnosis_overlap"]["matched"] == 2
        assert calls["n"] == 1

        again = client.post("/api/builder/compare", json=paths)
        assert again.status_code == 200
        saved = again.json()["earlier_matcher"]
        assert saved["counted"] is False
        assert saved["decisions"]["pairs"][0]["reason"] == "same condition"
        assert calls["n"] == 1

        calls["reason"] = "replaced"
        replaced = client.post("/api/builder/compare/match", json={**paths, "cost_limit_usd": 2})
        assert replaced.status_code == 200
        assert replaced.json()["diagnoses"]["llm_matches"][0]["reason"] == "replaced"
        assert calls["n"] == 2

        def explode(*_args, **_kwargs):
            raise RuntimeError("provider rejected sk-secret-value")

        monkeypatch.setattr("app.diagnosis_matcher.invoke_diagnosis_matcher", explode)
        failed = client.post("/api/builder/compare/match", json={**paths, "cost_limit_usd": 2})
        assert failed.status_code == 503
        assert "sk-secret-value" not in failed.text
        assert failed.json()["detail"] == "Diagnosis matching failed."
        kept = client.post("/api/builder/compare", json=paths)
        assert kept.json()["earlier_matcher"]["decisions"]["pairs"][0]["reason"] == "replaced"
    finally:
        for folder in (run_a, run_b):
            discard_run_state(folder)
            for child in sorted(folder.rglob("*"), reverse=True):
                if child.is_file() or child.is_symlink():
                    child.unlink()
                elif child.is_dir():
                    child.rmdir()
            if folder.exists():
                folder.rmdir()


class _Scripted:
    def __init__(self) -> None:
        self.calls = 0
        self.messages: list[list] = []

    def bind_tools(self, tools):
        assert len(tools) == 1
        assert tools[0].name == "record_match"
        return self

    def invoke(self, messages):
        self.messages.append(list(messages))
        self.calls += 1
        if self.calls == 1:
            return _message(
                [
                    {
                        "name": "record_match",
                        "args": {"action": "pair", "diagnosis_a": "a1", "diagnosis_b": "b1", "reason": "same"},
                        "id": "c1",
                    }
                ]
            )
        if self.calls == 2:
            return _message(
                [
                    {
                        "name": "record_match",
                        "args": {"action": "pair", "diagnosis_a": "a1", "diagnosis_b": "b2", "reason": "again"},
                        "id": "c2",
                    }
                ]
            )
        return _message([])


class _message:
    def __init__(self, tool_calls: list) -> None:
        self.content = ""
        self.tool_calls = tool_calls
