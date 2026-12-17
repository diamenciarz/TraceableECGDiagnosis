"""STA-217: caches that declare kb_id read it from cache_input_versions."""

from __future__ import annotations

from pathlib import Path

from symptom_detection.cache_input_versions import current, kb_dir, kb_id, kb_id_from_record
from app.cache_inputs import KB_HASH, KB_ID, registered_caches
from symptom_detection.rule_cache import run_key_from_graph_path


def test_kb_id_and_kb_dir_for_paths_and_empty():
    assert kb_id("") == ""
    assert kb_id("sample.graphml") == "sample"
    assert kb_id("run_a/Graph.graphml") == "run_a_Graph"
    assert kb_id("run_a/checkpoints/0001_v2/Graph.graphml") == "run_a_0001_v2_Graph"
    assert kb_dir("run_a/Graph.graphml") == kb_id("run_a/Graph.graphml")
    assert kb_dir("") == run_key_from_graph_path("")
    now = current(graph_path="run_a/Graph.graphml")
    assert now[KB_ID] == "run_a_Graph"
    assert now.get(KB_HASH)
    assert current(graph_path="") == {KB_ID: ""}


def test_kb_id_from_record_uses_stored_then_graph_path_else_none():
    assert kb_id_from_record({"kb_id": "run_a_Graph"}) == "run_a_Graph"
    assert kb_id_from_record({"graph_path": "run_b/Graph.graphml"}) == "run_b_Graph"
    assert kb_id_from_record({"assignments": []}) is None
    assert kb_id_from_record(None) is None


def test_registered_caches_that_declare_kb_id_read_the_owner(tmp_path: Path, monkeypatch):
    from app import (
        context_tabs_cache,
        diagnosis_match_cache,
        patient_assignment_cache,
        reasoning_cache,
    )
    from symptom_detection import rule_cache
    from symptom_detection.delineation_cache import SignalDelineationCache

    declaring = {cache.name for cache in registered_caches() if KB_HASH in cache.inputs}
    assert declaring == {
        "context_tabs",
        "diagnosis_match",
        "patient_assignment",
        "reasoning_results",
        "rule_snapshots",
    }

    graph = "run_a/Graph.graphml"
    ident = kb_id(graph)
    monkeypatch.setattr(patient_assignment_cache, "CACHE_DIR", tmp_path / "assignment")
    monkeypatch.setattr(rule_cache, "CACHE_DIR", tmp_path / "rules")
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", tmp_path / "reasoning")
    monkeypatch.setattr(diagnosis_match_cache, "CACHE_DIR", tmp_path / "match")
    monkeypatch.setattr("app.kb_identity.DELETED_HASHES_PATH", tmp_path / "deleted_kb_hashes.json")
    rule_cache.clear_rule_cache()
    reasoning_cache.clear_reasoning_cache()

    saved = patient_assignment_cache.save_assignment_cache(
        graph,
        "demo",
        "uploaded:demo/rec",
        [{"node_name": "age", "value": 70, "datatype": "number"}],
    )
    assert saved["kb_id"] == ident
    loaded = patient_assignment_cache.load_assignment_cache(graph, "demo", "uploaded:demo/rec")
    assert loaded is not None
    assert kb_id_from_record(loaded) == ident
    assert loaded.get("kb_id") == ident
    assert loaded.get("kb_hash")
    assert loaded.get("inputs")

    delin = SignalDelineationCache(source_mtime=1.0, n_samples=100)
    rule_entry = rule_cache.get_rule_cache(
        "uploaded:demo/rec", graph, 1.0, delin, "NeurokitDwt", patient_id="demo",
    )
    rule_cache.save_rule_cache("uploaded:demo/rec", kb_dir(graph), rule_entry)

    reasoning = reasoning_cache.get_reasoning_cache("uploaded:demo/rec", graph, 1.0, delin, "NeurokitDwt", "V10")
    reasoning_cache.save_reasoning_cache("uploaded:demo/rec", kb_dir(graph), reasoning)
    assert reasoning.inputs.get("kb_hash")

    match_path = diagnosis_match_cache.disk_path(graph, "run_b/Graph.graphml")
    assert match_path.name.endswith(".json")

    token = context_tabs_cache.graph_version_token(graph_path=graph)
    assert token.startswith("kb1:")


def test_active_kb_id_comes_from_the_owner(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    from app import active_kb
    from app.config import settings
    from app.main import app

    graph_root = tmp_path / "graphs"
    relative = "run_a/Graph.graphml"
    path = graph_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<?xml version="1.0"?><graphml></graphml>', encoding="utf-8")
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(settings, "graph_root", graph_root)
    client = TestClient(app)
    saved = client.post("/api/active-kb", json={"path": relative})
    assert saved.status_code == 200
    assert saved.json()["kb_id"] == kb_id(relative)
    assert saved.json()["kb_id"] == current(graph_path=relative)[KB_ID]
