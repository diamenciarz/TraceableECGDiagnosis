"""STA-277 acceptance: content-hash cache keys, stamps, legacy, rekey."""

from __future__ import annotations

from ecgpipeline.content_hash import LOADING_NONE
import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.cache_keys import (
    IncompleteCacheInputs,
    agent_prompt_version,
    CONTEXT_TABS_INPUT_FIELDS,
    build_context_tabs_inputs,
    build_patient_values_inputs,
    build_reasoning_inputs,
    context_tabs_key,
    judge_key,
    patient_values_key_hash,
    reasoning_key_hash,
    require_complete_inputs,
)
from app.kb_identity import (
    KB_STAMP_NAME,
    graph_sha256,
    kb_hash_for_graph,
    set_graph_hash_fn,
    stamp_completed_run,
    write_stamp,
)
from ecgpipeline.content_hash import (
    cache_key_hash,
    compute_kb_hash,
    documents_content_hash,
    key_disk_path,
    key_filename,
    signal_content_hash,
)
from evaluation.delineation_cache import load_entry, save_entry


GRAPHML = """<?xml version="1.0"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="type" for="node" attr.name="type" attr.type="string"/>
  <graph edgedefault="directed">
    <node id="{name}">
      <data key="type">Patient</data>
    </node>
  </graph>
</graphml>
"""


def _write_graph(path: Path, name: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(GRAPHML.format(name=name), encoding="utf-8")
    return path


def _write_npy(path: Path, seed: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    np.save(path, rng.normal(size=(12, 64)).astype(np.float32))
    return path


def _finish_run(run_dir: Path, name: str = "kb") -> Path:
    graph = _write_graph(run_dir / "Graph.graphml", name)
    (run_dir / "continuation.json").write_text(
        json.dumps({"status": "completed", "agent_name": "V2"}),
        encoding="utf-8",
    )
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"status": "completed", "extra": {"selection_hash": "a" * 64}}),
        encoding="utf-8",
    )
    return graph


@pytest.fixture
def cache_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    from app import (
        context_tabs_cache,
        diagnosis_match_cache,
        patient_assignment_cache,
        reasoning_cache,
    )
    from symptom_detection import delineation_cache, rule_cache
    from app import cache_cli
    from app.kb_identity import DELETED_HASHES_PATH

    roots = {
        "assignment": tmp_path / "assignment",
        "rules": tmp_path / "rules",
        "reasoning": tmp_path / "reasoning",
        "tabs": tmp_path / "tabs",
        "delineation": tmp_path / "delineation",
        "match": tmp_path / "match",
        "session": tmp_path / "rekey_session.json",
        "deleted": tmp_path / "deleted_kb_hashes.json",
    }
    monkeypatch.setattr(patient_assignment_cache, "CACHE_DIR", roots["assignment"])
    monkeypatch.setattr(rule_cache, "CACHE_DIR", roots["rules"])
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", roots["reasoning"])
    monkeypatch.setattr(context_tabs_cache, "CACHE_DIR", roots["tabs"])
    monkeypatch.setattr(delineation_cache, "CACHE_DIR", roots["delineation"])
    monkeypatch.setattr(diagnosis_match_cache, "CACHE_DIR", roots["match"])
    monkeypatch.setattr(cache_cli, "SESSION_PATH", roots["session"])
    monkeypatch.setattr("app.kb_identity.DELETED_HASHES_PATH", roots["deleted"])
    rule_cache.clear_rule_cache()
    reasoning_cache.clear_reasoning_cache()
    context_tabs_cache.clear_memory()
    yield roots
    rule_cache.clear_rule_cache()
    reasoning_cache.clear_reasoning_cache()
    context_tabs_cache.clear_memory()
    set_graph_hash_fn(None)


def test_eval_scripts_delineate_through_shared_cache(
    cache_dirs: dict[str, Path], tmp_path: Path
) -> None:
    from evaluation import delineation_cache as shared
    from evaluation import ludb_eval, ptbxl_eval, staff_eval

    assert staff_eval.load_cached is shared.load_cached
    assert staff_eval.save_cached is shared.save_cached
    assert ludb_eval.load_cached is shared.load_cached
    assert ludb_eval.save_cached is shared.save_cached
    assert ptbxl_eval.load_cached is shared.load_cached
    assert ptbxl_eval.save_cached is shared.save_cached

    npy = _write_npy(tmp_path / "eval" / "signal.npy")
    payload = {"beats": [1], "ir": {}, "cleaned": {}}
    for module in (staff_eval, ludb_eval, ptbxl_eval):
        module.save_cached(npy, "NeurokitDwt", payload, signal_id="dataset:demo/1")
    files = list(cache_dirs["delineation"].glob("*.pkl"))
    assert len(files) == 1
    hit = staff_eval.load_cached(npy, "NeurokitDwt")
    assert hit is not None
    assert hit["beats"] == [1]


def test_one_delineation_cache_same_bytes_two_ids(cache_dirs: dict[str, Path], tmp_path: Path) -> None:
    npy = _write_npy(tmp_path / "signal.npy")
    digest = signal_content_hash(npy)
    first = save_entry(digest, "NeurokitDwt", {"beats": [1], "covered_ranges": []}, loading=LOADING_NONE, signal_id="uploaded:a/x")
    second = load_entry(digest, "NeurokitDwt", loading=LOADING_NONE)
    assert second is not None
    assert second["beats"] == [1]
    save_entry(digest, "NeurokitDwt", {"beats": [1], "covered_ranges": []}, loading=LOADING_NONE, signal_id="uploaded:b/y")
    files = list(cache_dirs["delineation"].glob("*.pkl"))
    assert len(files) == 1
    npy.write_bytes(npy.read_bytes() + b"\x00")
    changed = signal_content_hash(npy)
    assert changed != digest
    assert load_entry(changed, "NeurokitDwt", loading=LOADING_NONE) is None
    assert first["inputs"]["signal_content"] == digest


def test_paid_cache_key_misses_and_id_hit() -> None:
    base = build_patient_values_inputs(
        signal_content="sh1:aaa",
        documents=[{"name": "c", "text": "hello"}],
        nodes=[{"node_name": "age", "datatype": "number"}],
        model_id="m1",
        prompt_version="v1",
    )
    key = patient_values_key_hash(base)
    assert patient_values_key_hash({**base, "signal_content": "sh1:bbb"}) != key
    assert patient_values_key_hash({**base, "context_hash": "ch1:other"}) != key
    swapped = {**base, "patient_nodes_hash": "pn1:other"}
    assert patient_values_key_hash(swapped) != key
    assert patient_values_key_hash({**base, "model_id": "m2"}) != key
    assert patient_values_key_hash({**base, "prompt_version": "v2"}) != key
    # signal id is not in the key
    assert "signal_id" not in base

    reasoning = build_reasoning_inputs(
        signal_content="sh1:aaa",
        documents=[{"name": "c", "text": "hello", "link": "", "source": ""}],
        annotations=[],
        kb_hash="kb1:aaaa",
        model_id="m1",
        prompt_version="V8",
        delineation_key="dk1:d",
        values_key="ck1:v",
        rules_key="rk1:rules",
        labels_digest="lb1:test",
    )
    rkey = reasoning_key_hash(reasoning)
    assert reasoning_key_hash({**reasoning, "kb_hash": "kb1:bbbb"}) != rkey
    assert reasoning_key_hash({**reasoning, "documents_hash": "dh1:other"}) != rkey
    tabs = build_context_tabs_inputs(
        kind="patient_context",
        kb_hash="kb1:aaaa",
        model_id="m1",
        prompt_version="V8",
        records_hash="ck1:records",
        signal_content="-",
        mapped_context_hash="-",
        candidates="-",
    )
    assert set(tabs) == set(CONTEXT_TABS_INPUT_FIELDS)
    tkey = context_tabs_key(tabs)
    assert context_tabs_key({**tabs, "model_id": "m2"}) != tkey
    assert context_tabs_key({**tabs, "records_hash": "ck1:other"}) != tkey
    assert context_tabs_key({**tabs, "candidates": "dx-a"}) != tkey
    assert context_tabs_key({**tabs, "signal_content": "-"}) == tkey
    dashed = dict(tabs)
    dashed["records_hash"] = "-"
    assert context_tabs_key(dashed) != tkey
    require_complete_inputs("context_tabs", dashed)
    with pytest.raises(IncompleteCacheInputs):
        require_complete_inputs("context_tabs", {**tabs, "records_hash": ""})


def test_kb_by_content_rename_touch_rebuild_fork(tmp_path: Path) -> None:
    run = tmp_path / "run_a"
    graph = _finish_run(run, "alpha")
    stamp = stamp_completed_run(run)
    hashed = stamp["kb_hash"]
    renamed = tmp_path / "renamed"
    run.rename(renamed)
    assert kb_hash_for_graph(renamed / "Graph.graphml") == hashed
    graph_sha256(renamed / "Graph.graphml")
    os.utime(renamed / "Graph.graphml", None)
    assert kb_hash_for_graph(renamed / "Graph.graphml") == hashed

    rebuilt = tmp_path / "run_a"
    _finish_run(rebuilt, "alpha")
    other = stamp_completed_run(rebuilt)
    assert other["kb_hash"] != hashed

    fork = tmp_path / "fork"
    _finish_run(fork, "alpha")
    forked = stamp_completed_run(fork)
    assert forked["kb_hash"] != hashed
    assert forked["kb_uid"] != stamp["kb_uid"]


def test_stamp_once_and_listing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / "runs" / "run_a"
    _finish_run(run, "listed")
    calls: list[Path] = []

    def spy(path: Path) -> str:
        calls.append(path)
        return "deadbeef" * 4

    set_graph_hash_fn(spy)
    first = stamp_completed_run(run)
    assert (run / KB_STAMP_NAME).is_file()
    assert first["kb_hash"].startswith("kb1:")
    n_hash = len(calls)
    again = stamp_completed_run(run)
    assert again["kb_hash"] == first["kb_hash"]
    assert len(calls) == n_hash
    set_graph_hash_fn(None)

    unstamped = tmp_path / "runs" / "run_b"
    graph = _finish_run(unstamped, "b")
    monkeypatch.setattr("app.kb_identity.RUNS_DIR", tmp_path / "runs")
    assert not (unstamped / KB_STAMP_NAME).is_file()
    hashed = kb_hash_for_graph(graph)
    assert hashed.startswith("kb1:")
    assert (unstamped / KB_STAMP_NAME).is_file()


def test_delete_kb_counts_dry_run_and_409(
    cache_dirs: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from app import active_kb, graph_service
    from app.cache_inputs import knowledge_base_deleted
    from app.config import settings
    from symptom_detection.delineation_cache import SignalDelineationCache, save_cache
    from app.main import app
    from app.patient_assignment_cache import save_assignment_cache
    from app.reasoning_cache import ReasoningCacheEntry, get_reasoning_cache, save_reasoning_cache
    from symptom_detection.rule_cache import get_rule_cache, kb_dir, save_rule_cache
    from app.context_tabs_cache import store_tabs
    from app.diagnosis_match_cache import save_match_cache
    from app.cache_resolve import kb_hash_for

    graph_root = tmp_path / "graphs"
    a = graph_root / "a.graphml"
    b = graph_root / "b.graphml"
    _write_graph(a, "A")
    _write_graph(b, "B")
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(graph_service, "ARCHIVIZED_RUNS_V2_DIR", tmp_path / "archivized_v2")

    signal = "uploaded:demo/rec"
    for relative in ("a.graphml", "b.graphml"):
        save_assignment_cache(
            relative,
            "demo",
            signal,
            [{"node_name": "age", "value": 1, "datatype": "number"}],
        )
        delin = SignalDelineationCache(source_mtime=1.0, n_samples=10)
        save_cache(signal, "NeurokitDwt", delin)
        entry = get_rule_cache(signal, relative, 1.0, delin, "NeurokitDwt", patient_id="demo")
        entry.store.store(0, {"satisfied_rules": [relative], "visualization": []}, 0, 4, [1])
        save_rule_cache(signal, kb_dir(relative), entry)
        reasoning = get_reasoning_cache(signal, relative, 1.0, delin, "NeurokitDwt", "V10")
        reasoning.log = {"report": [relative]}
        save_reasoning_cache(signal, kb_dir(relative), reasoning)
        from app.cache_keys import build_context_tabs_inputs

        store_tabs(
            "demo",
            build_context_tabs_inputs(
                kind="patient_context",
                kb_hash=kb_hash_for(relative),
                model_id="m",
                prompt_version="V8",
                records_hash="-",
                signal_content="-",
                mapped_context_hash="-",
                candidates="-",
            ),
            "patient_context",
            [{"id": relative}],
            graph_path=relative,
        )
        save_match_cache(relative, "other.graphml", {"pairs": [{"a": relative}]})

    assert list(cache_dirs["assignment"].glob("*.json"))
    assert list(cache_dirs["rules"].glob("*.pkl"))
    hash_a = kb_hash_for("a.graphml")
    hash_b = kb_hash_for("b.graphml")
    dry = knowledge_base_deleted(kb_hash=hash_a, graph_path="a.graphml", dry_run=True)
    assert dry["patient_assignment"] >= 1
    assert dry["rule_snapshots"] >= 1
    assert dry["reasoning_results"] >= 1
    assert dry["context_tabs"] >= 1
    assert dry["diagnosis_match"] >= 1
    assert cache_dirs["assignment"].exists()
    applied = knowledge_base_deleted(kb_hash=hash_a, graph_path="a.graphml")
    assert applied == dry
    from app.patient_assignment_cache import load_assignment_cache

    assert load_assignment_cache("a.graphml", "demo", signal) is None
    assert load_assignment_cache("b.graphml", "demo", signal) is not None
    assert any(cache_dirs["delineation"].rglob("*"))
    assert hash_b != hash_a

    client = TestClient(app)
    client.post("/api/active-kb", json={"path": "b.graphml"})
    refused = client.delete("/api/graphs", params={"path": "b.graphml"})
    assert refused.status_code == 409


def test_annotations_change_reasoning_hash_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    npy = _write_npy(tmp_path / "sig" / "signal.npy")
    label = npy.with_name("label.json")
    label.write_text(
        json.dumps({"fs": 500, "n_samples": 64, "channels": ["I"]}),
        encoding="utf-8",
    )
    ann = npy.with_name("annotations.json")
    monkeypatch.setattr(
        "symptom_detection.signal_catalog.find_record",
        lambda *_a, **_k: SimpleNamespace(npy_path=npy, json_path=label),
    )
    from app.cache_resolve import patient_documents_for, reasoning_documents_for

    sid = "uploaded:demo/rec"
    before_r = documents_content_hash(reasoning_documents_for(sid, tmp_path, tmp_path))
    before_p = patient_documents_for(sid, tmp_path, tmp_path)
    ann.write_text('{"schema":1,"diagnoses":[{"label":"pain"}]}', encoding="utf-8")
    after_r = documents_content_hash(reasoning_documents_for(sid, tmp_path, tmp_path))
    after_p = patient_documents_for(sid, tmp_path, tmp_path)
    assert after_r != before_r
    assert after_p == before_p
    ann.write_text('{"schema":1,"diagnoses":[{"label":"edited"}]}', encoding="utf-8")
    edited = documents_content_hash(reasoning_documents_for(sid, tmp_path, tmp_path))
    assert edited != after_r
    ann.unlink()
    removed = documents_content_hash(reasoning_documents_for(sid, tmp_path, tmp_path))
    assert removed == before_r

    from app.cache_resolve import _annotation_documents

    assert _annotation_documents("dataset:ludb/1", tmp_path, tmp_path) == []

    pv = build_patient_values_inputs(
        signal_content="sh1:x",
        documents=[{"name": "c", "text": "t"}],
        nodes=[{"node_name": "age"}],
        model_id="m",
        prompt_version="v1",
    )
    assert patient_values_key_hash(pv) == patient_values_key_hash(pv)


def test_separate_rules_keys_and_shared_values(tmp_path: Path) -> None:
    from app.cache_keys import build_rule_inputs, rule_key_hash

    values = build_patient_values_inputs(
        signal_content="sh1:sig",
        documents=[{"name": "c", "text": "t"}],
        nodes=[{"node_name": "age"}],
        model_id="m",
        prompt_version="v1",
    )
    values_key = patient_values_key_hash(values)
    rule_a = rule_key_hash(
        build_rule_inputs(
            values_key=values_key,
            kb_hash="kb1:aaaa",
            scripts_hash="sa",
            delineation_key="dk1:d",
            strategy="NeurokitDwt",
        )
    )
    rule_b = rule_key_hash(
        build_rule_inputs(
            values_key=values_key,
            kb_hash="kb1:bbbb",
            scripts_hash="sb",
            delineation_key="dk1:d",
            strategy="NeurokitDwt",
        )
    )
    assert rule_a != rule_b
    changed_model = build_patient_values_inputs(
        signal_content="sh1:sig",
        documents=[{"name": "c", "text": "t"}],
        nodes=[{"node_name": "age"}],
        model_id="m2",
        prompt_version="v1",
    )
    values_key_2 = patient_values_key_hash(changed_model)
    assert values_key_2 != values_key
    rule_changed = rule_key_hash(
        build_rule_inputs(
            values_key=values_key_2,
            kb_hash="kb1:aaaa",
            scripts_hash="sa",
            delineation_key="dk1:d",
            strategy="NeurokitDwt",
        )
    )
    assert rule_changed != rule_a


def test_judge_key_independent_of_reasoning() -> None:
    reasoning = reasoning_key_hash(
        build_reasoning_inputs(
            signal_content="sh1:a",
            documents=[{"name": "c", "text": "t"}],
            annotations=[],
            kb_hash="kb1:a",
            model_id="m",
            prompt_version="V8",
            delineation_key="dk1:d",
            values_key="ck1:v",
            rules_key="rk1:rules",
            labels_digest="lb1:test",
        )
    )
    hashed = cache_key_hash({"diagnosis_ranking": [{"name": "STEMI"}]})
    j1 = judge_key(reasoning, "judge-a", "v1", hashed)
    j2 = judge_key(reasoning, "judge-b", "v1", hashed)
    j3 = judge_key(reasoning, "judge-a", "v2", hashed)
    assert j1 != j2
    assert j1 != j3
    assert (
        judge_key(
            reasoning,
            "judge-a",
            "v1",
            cache_key_hash({"diagnosis_ranking": [{"name": "Flutter"}]}),
        )
        != j1
    )
    assert judge_key(reasoning, "judge-a", "v1", hashed) == j1
    assert reasoning_key_hash(
        build_reasoning_inputs(
            signal_content="sh1:a",
            documents=[{"name": "c", "text": "t"}],
            annotations=[],
            kb_hash="kb1:a",
            model_id="m",
            prompt_version="V8",
            delineation_key="dk1:d",
            values_key="ck1:v",
            rules_key="rk1:rules",
            labels_digest="lb1:test",
        )
    ) == reasoning


def test_agent_prompt_version_is_the_version_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert agent_prompt_version("patient_values", "V1") == "V1"
    assert agent_prompt_version("reasoning", "V8") == "V8"
    assert agent_prompt_version("judge", "v1") == "v1"
    r8 = build_reasoning_inputs(
        signal_content="sh1:a",
        documents=[],
        annotations=[],
        kb_hash="kb1:a",
        model_id="m",
        prompt_version=agent_prompt_version("reasoning", "V8"),
        delineation_key="dk1:d",
        values_key="ck1:v",
        rules_key="rk1:rules",
        labels_digest="lb1:test",
    )
    r8_other = {**r8, "prompt_version": "V8-other"}
    assert reasoning_key_hash(r8) != reasoning_key_hash(r8_other)
    from reasoning.paths import reasoning_run_dir, resolve_reasoning_run_dir

    v8_dir = reasoning_run_dir("kb", "uploaded", "demo", "rec", "V8")
    other_dir = reasoning_run_dir("kb", "uploaded", "demo", "rec", "V8-other")
    assert v8_dir != other_dir
    from reasoning import paths as rpaths

    monkeypatch_root = tmp_path / "runs"
    monkeypatch.setattr(rpaths, "REASONING_RUNS_ROOT", monkeypatch_root)
    base = monkeypatch_root / "kb" / "uploaded" / "demo" / "rec"
    versioned = base / "V8"
    versioned.mkdir(parents=True)
    (versioned / "report.md").write_text("v8 run", encoding="utf-8")
    resolved = resolve_reasoning_run_dir("kb", "uploaded", "demo", "rec", "V8")
    assert resolved == versioned


def _forbid_model(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """The miss path must not reach the LLM seam."""
    calls = {"n": 0}

    def boom(*_args: object, **_kwargs: object) -> None:
        calls["n"] += 1
        raise AssertionError("model should not be called")

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", boom)
    monkeypatch.setattr("app.mapping_service.run_patient_mapping", boom)
    return calls


def _assignment_body(inputs: dict[str, str]) -> dict[str, object]:
    from app.patient_assignment_cache import SCHEMA_VERSION, STATUS_OK

    return {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS_OK,
        "assignments": [{"node_name": "age", "value": 70, "datatype": "number"}],
        "inputs": inputs,
        "legacy": False,
        "patient_id": "demo",
        "signal_id": "uploaded:demo/rec",
        "graph_path": "g.graphml",
    }


def test_ah1_assignment_entry_misses_on_the_exact_key(
    cache_dirs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from ecgpipeline.atomic_io import write_text_atomic
    from app.patient_assignment_cache import CACHE_DIR, load_assignment_cache

    calls = _forbid_model(monkeypatch)
    current = build_patient_values_inputs(
        signal_content="sh1:" + "a" * 64,
        documents=[{"name": "c", "text": "hello"}],
        nodes=[{"node_name": "age", "datatype": "number"}],
        model_id="m1",
        prompt_version=agent_prompt_version("patient_values", "V1"),
    )
    ah1_inputs = dict(current)
    ah1_inputs["prompt_version"] = "V1:ah1:0123456789abcdef"
    current_key = patient_values_key_hash(current)
    ah1_key = patient_values_key_hash(ah1_inputs)
    assert current["prompt_version"] == "V1"
    assert ":ah1:" in ah1_inputs["prompt_version"]
    assert current_key != ah1_key
    assert ":" not in key_filename(ah1_key, ".json")
    ah1_path = key_disk_path(CACHE_DIR, ah1_key, ".json")
    write_text_atomic(ah1_path, json.dumps(_assignment_body(ah1_inputs)))
    assert load_assignment_cache("g.graphml", "demo", "uploaded:demo/rec", inputs=current) is None
    assert (
        load_assignment_cache(
            "g.graphml", "demo", "uploaded:demo/rec", inputs=current, allow_legacy=True
        )
        is None
    )
    current_path = key_disk_path(CACHE_DIR, current_key, ".json")
    write_text_atomic(current_path, json.dumps(_assignment_body(current)))
    hit = load_assignment_cache("g.graphml", "demo", "uploaded:demo/rec", inputs=current)
    assert hit is not None
    assert hit["assignments"][0]["value"] == 70
    assert calls["n"] == 0
    del cache_dirs


def test_reasoning_exact_key_misses_ah1_while_scan_can_still_serve_it(
    cache_dirs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from ecgpipeline.atomic_io import write_pickle_atomic
    from app.reasoning_cache import (
        CACHE_DIR,
        REASONING_CACHE_VERSION,
        _content_key,
        _entry_for_content_key,
        _reasoning_inputs,
        clear_reasoning_cache,
        get_reasoning_cache,
        load_reasoning_log,
    )

    calls = _forbid_model(monkeypatch)
    signal_id = "uploaded:sta382/rec"
    graph = "g.graphml"
    clear_reasoning_cache()
    current_inputs = _reasoning_inputs(signal_id, graph, agent_version="V10", strategy="NeurokitDwt")
    current_key = _content_key(signal_id, graph, agent_version="V10", strategy="NeurokitDwt")
    ah1_inputs = dict(current_inputs)
    ah1_inputs["prompt_version"] = f"{current_inputs['prompt_version']}:ah1:0123456789abcdef"
    ah1_key = reasoning_key_hash(ah1_inputs)
    assert current_key != ah1_key
    assert ":" not in key_filename(ah1_key, ".pkl")
    body = {
        "diagnoses": {
            "STEMI": {
                "active_r_peaks": [],
                "motivations": [],
                "action": "keep",
                "recording_active": True,
            }
        },
        "log": {"events": [{"kind": "note"}]},
        "order": ["STEMI"],
        "legacy": False,
        "cache_version": REASONING_CACHE_VERSION,
        "agent_version": "V10",
        "signal_id": signal_id,
        "graph_path": graph,
    }
    ah1_path = key_disk_path(CACHE_DIR, ah1_key, ".pkl")
    write_pickle_atomic(ah1_path, {**body, "inputs": ah1_inputs})
    assert _entry_for_content_key(signal_id, current_key) is None
    exact = _entry_for_content_key(signal_id, ah1_key)
    assert exact is not None
    assert "STEMI" in exact.diagnoses
    # STA-423 D5: a prompt-version difference is not an exempt field. The old
    # "newest pickle" scan served it; the narrowed fallback does not.
    missed_ah1 = get_reasoning_cache(signal_id, graph, 0.0, None, "NeurokitDwt", "V10")
    assert "STEMI" not in missed_ah1.diagnoses
    assert load_reasoning_log(signal_id, graph, delineation_strategy="NeurokitDwt") is None
    # An exempt field (the rules key) still falls back to the saved report.
    rules_inputs = dict(current_inputs)
    rules_inputs["rules_key"] = "ck1:edited-rules-key"
    write_pickle_atomic(
        key_disk_path(CACHE_DIR, reasoning_key_hash(rules_inputs), ".pkl"),
        {**body, "inputs": rules_inputs},
    )
    clear_reasoning_cache()
    served = get_reasoning_cache(signal_id, graph, 0.0, None, "NeurokitDwt", "V10")
    assert "STEMI" in served.diagnoses
    logged = load_reasoning_log(signal_id, graph, delineation_strategy="NeurokitDwt")
    assert logged is not None
    assert logged.get("events")
    clear_reasoning_cache()
    stranger = "uploaded:sta382/nobody"
    missed = get_reasoning_cache(stranger, graph, 0.0, None, "NeurokitDwt", "V10")
    assert "STEMI" not in missed.diagnoses
    assert not missed.log
    assert calls["n"] == 0
    del cache_dirs


def test_deleted_kb_write_refused_after_restart(cache_dirs: dict[str, Path], tmp_path: Path) -> None:
    from symptom_detection.cache_input_versions import reset_for_tests, write_if_current
    from app.kb_identity import mark_kb_deleted, kb_hash_writable
    from app.patient_assignment_cache import CACHE_INPUTS, save_assignment_cache, load_assignment_cache

    ident = "kb1:deletedhash0001"
    mark_kb_deleted(ident, cache_dirs["deleted"])
    reset_for_tests()
    assert kb_hash_writable(ident, cache_dirs["deleted"]) is False
    written = {"n": 0}

    def _write() -> int:
        written["n"] += 1
        return 1

    assert write_if_current(CACHE_INPUTS, _write, kb_hash=ident) is None
    assert written["n"] == 0
    save_assignment_cache(
        "gone.graphml",
        "demo",
        "uploaded:demo/rec",
        [{"node_name": "age", "value": 1, "datatype": "number"}],
    )
    assert load_assignment_cache("gone.graphml", "demo", "uploaded:demo/rec") is not None


def test_paid_writer_requires_complete_inputs(cache_dirs: dict[str, Path]) -> None:
    from app.patient_assignment_cache import save_assignment_cache, load_assignment_cache

    saved = save_assignment_cache(
        "g.graphml",
        "demo",
        "uploaded:demo/rec",
        [{"node_name": "age", "value": 1, "datatype": "number"}],
    )
    assert saved.get("inputs")
    require_complete_inputs("patient_assignment", saved["inputs"])
    loaded = load_assignment_cache("g.graphml", "demo", "uploaded:demo/rec")
    assert loaded is not None
    assert loaded.get("legacy") is False
    with pytest.raises(IncompleteCacheInputs):
        require_complete_inputs("patient_assignment", {"signal_content": "sh1:x"})


def test_legacy_and_rekey_cli(cache_dirs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.cache_cli import clear_legacy, rekey
    from app.patient_assignment_cache import CACHE_DIR, SCHEMA_VERSION, load_assignment_cache

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    legacy_path = CACHE_DIR / "g" / "demo" / "uploaded" / "demo" / "rec.json"
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "status": "ok",
                "kb_id": "g",
                "graph_path": "g.graphml",
                "patient_id": "demo",
                "signal_id": "uploaded:demo/rec",
                "assignments": [{"node_name": "age", "value": 9}],
            }
        ),
        encoding="utf-8",
    )
    dry = rekey(apply=False)
    assert dry["would_move"] == 0
    assert dry["legacy"] >= 1
    named = [item for item in dry["items"] if item.get("status") == "legacy"]
    assert named and named[0]["missing_inputs"]
    cache_dirs["session"].unlink(missing_ok=True)
    with pytest.raises(RuntimeError):
        rekey(apply=True)
    rekey(apply=False)
    applied = rekey(apply=True)
    assert applied.get("moved", 0) == 0
    again = rekey(apply=True)
    assert again.get("moved", 0) == 0
    loaded = load_assignment_cache("g.graphml", "demo", "uploaded:demo/rec", allow_legacy=True)
    assert loaded is not None
    assert loaded.get("legacy") is True
    assert load_assignment_cache("g.graphml", "demo", "uploaded:demo/rec") is None

    complete = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "patient_id": "demo",
        "signal_id": "uploaded:demo/complete",
        "assignments": [{"node_name": "age", "value": 1}],
        "inputs": {
            "signal_content": "sh1:" + "a" * 64,
            "context_hash": "ch1:abcdabcdabcdabcd",
            "patient_nodes_hash": "pn1:abcdabcdabcdabcd",
            "model_id": "m",
            "prompt_version": "v1:ah1:abcdabcdabcdabcd",
        },
    }
    old = CACHE_DIR / "old-complete.json"
    old.write_text(json.dumps(complete), encoding="utf-8")
    npy = _write_npy(tmp_path / "complete" / "signal.npy")
    monkeypatch.setattr(
        "app.cache_cli._signal_exists",
        lambda signal_id: signal_id == "uploaded:demo/complete",
    )
    plan = rekey(apply=False)
    assert plan["would_move"] >= 1
    moved = rekey(apply=True)
    assert moved["moved"] >= 1
    second = rekey(apply=True)
    assert second["moved"] == 0

    missing = dict(complete)
    missing["signal_id"] = "uploaded:demo/missing"
    miss_path = CACHE_DIR / "missing.json"
    miss_path.write_text(json.dumps(missing), encoding="utf-8")
    plan_missing = rekey(apply=False)
    assert plan_missing["missing_signal"] >= 1
    assert miss_path.is_file()

    os.utime(legacy_path, (0, 0))
    cleared = clear_legacy(days=90, caches=["patient_assignment"])
    assert str(legacy_path) in cleared["removed"] or not legacy_path.is_file()
    del npy
