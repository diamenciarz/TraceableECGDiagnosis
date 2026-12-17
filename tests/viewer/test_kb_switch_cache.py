"""STA-217: switching the active KB never deletes caches keyed by KB id."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from fastapi.testclient import TestClient

from app import active_kb
from symptom_detection.cache_input_versions import kb_id
from app.config import settings
from symptom_detection.delineation_cache import SignalDelineationCache, clear_cache, save_cache
from app.main import app
from app.patient_assignment_cache import (
    load_assignment_cache,
    save_assignment_cache,
)
from app.reasoning_cache import (
    clear_reasoning_cache,
    get_reasoning_cache,
    save_reasoning_cache,
)
from symptom_detection.rule_cache import (
    RULE_CACHE_VERSION,
    clear_rule_cache,
    get_rule_cache,
    save_rule_cache,
)
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

client = TestClient(app)

KB_A = "run_a/Graph.graphml"
KB_B = "run_b/Graph.graphml"
KB_A_V2 = "run_a/checkpoints/0001_v2/Graph.graphml"
PATIENT = "demo"
SIGNAL = "uploaded:demo/rec"
STRATEGY = "NeurokitDwt"


def _write_graph(graph_root: Path, relative: str) -> str:
    path = graph_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    node = relative.replace("/", "_").replace(".", "_")
    path.write_text(
        '<?xml version="1.0"?>\n'
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n'
        '  <key id="type" for="node" attr.name="type" attr.type="string"/>\n'
        '  <graph edgedefault="directed">\n'
        f'    <node id="{node}">\n'
        '      <data key="type">Patient</data>\n'
        '    </node>\n'
        "  </graph>\n"
        "</graphml>\n",
        encoding="utf-8",
    )
    return relative


def _file_set(root: Path) -> set[str]:
    if not root.exists():
        return set()
    return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}


def _seed_rule(signal_id: str, graph_path: str, label: str) -> None:
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    delin.add_beats(
        [HeartbeatRecord(0, BeatBoundary(0, 400), {"II": {"R_peaks": 100}})],
        0,
        400,
    )
    save_cache(signal_id, STRATEGY, delin)
    entry = get_rule_cache(signal_id, graph_path, 3.0, delin, STRATEGY, patient_id=PATIENT)
    entry.store.store(0, {"satisfied_rules": [label], "visualization": []}, 0, 400, [100])
    save_rule_cache(signal_id, kb_id(graph_path), entry)


def test_kb_id_changes_when_a_new_version_is_published():
    first = kb_id(KB_A)
    second = kb_id(KB_A_V2)
    assert first == "run_a_Graph"
    assert second == "run_a_0001_v2_Graph"
    assert first != second


def test_switch_a_to_b_to_a_keeps_results_and_does_not_recompute(
    tmp_path: Path, monkeypatch,
) -> None:
    from app import (
        patient_assignment_cache,
        reasoning_cache,
    )
    from symptom_detection import delineation_cache, rule_cache

    graph_root = tmp_path / "graphs"
    _write_graph(graph_root, KB_A)
    _write_graph(graph_root, KB_B)
    settings_path = tmp_path / "active_kb.json"
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(patient_assignment_cache, "CACHE_DIR", tmp_path / "assignment")
    monkeypatch.setattr(rule_cache, "CACHE_DIR", tmp_path / "rules")
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", tmp_path / "reasoning")
    monkeypatch.setattr(delineation_cache, "CACHE_DIR", tmp_path / "delin")
    clear_cache()
    clear_rule_cache()
    clear_reasoning_cache()

    save_assignment_cache(
        KB_A,
        PATIENT,
        SIGNAL,
        [{"node_name": "age", "value": 70, "datatype": "number"}],
    )
    _seed_rule(SIGNAL, KB_A, "A_rule")
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    reasoning = get_reasoning_cache(SIGNAL, KB_A, 3.0, delin, STRATEGY, "V10")
    reasoning.log = {"report": ["A report"]}
    save_reasoning_cache(SIGNAL, kb_id(KB_A), reasoning)

    before = {
        "assignment": _file_set(tmp_path / "assignment"),
        "rules": _file_set(tmp_path / "rules"),
        "reasoning": _file_set(tmp_path / "reasoning"),
        "delin": _file_set(tmp_path / "delin"),
    }
    assert before["assignment"]
    assert before["rules"]
    assert before["reasoning"]
    assert before["delin"]

    published_b = client.post("/api/active-kb", json={"path": KB_B})
    assert published_b.status_code == 200
    assert published_b.json()["kb_id"] == kb_id(KB_B)
    assert published_b.json()["kb_id"] != kb_id(KB_A)

    assert load_assignment_cache(KB_B, PATIENT, SIGNAL) is None
    empty_rule = get_rule_cache(SIGNAL, KB_B, 3.0, delin, STRATEGY, patient_id=PATIENT)
    assert empty_rule.store.lookup(0) is None
    empty_reasoning = get_reasoning_cache(SIGNAL, KB_B, 3.0, delin, STRATEGY, "V10")
    assert empty_reasoning.log == {}

    published_a = client.post("/api/active-kb", json={"path": KB_A})
    assert published_a.status_code == 200
    assert published_a.json()["kb_id"] == kb_id(KB_A)

    clear_rule_cache()
    clear_reasoning_cache()
    restored = load_assignment_cache(KB_A, PATIENT, SIGNAL)
    assert restored is not None
    assert restored["kb_id"] == kb_id(KB_A)
    assert restored["assignments"][0]["value"] == 70
    restored_rule = get_rule_cache(SIGNAL, KB_A, 3.0, delin, STRATEGY, patient_id=PATIENT)
    assert restored_rule.store.lookup(0)["rules"]["satisfied_rules"] == ["A_rule"]
    restored_reasoning = get_reasoning_cache(SIGNAL, KB_A, 3.0, delin, STRATEGY, "V10")
    assert restored_reasoning.log == {"report": ["A report"]}

    after = {
        "assignment": _file_set(tmp_path / "assignment"),
        "rules": _file_set(tmp_path / "rules"),
        "reasoning": _file_set(tmp_path / "reasoning"),
        "delin": _file_set(tmp_path / "delin"),
    }
    assert after == before


def test_new_kb_version_gets_a_new_id_and_old_results_still_load(
    tmp_path: Path, monkeypatch,
) -> None:
    from app import patient_assignment_cache

    graph_root = tmp_path / "graphs"
    _write_graph(graph_root, KB_A)
    _write_graph(graph_root, KB_A_V2)
    settings_path = tmp_path / "active_kb.json"
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(patient_assignment_cache, "CACHE_DIR", tmp_path / "assignment")

    save_assignment_cache(
        KB_A,
        PATIENT,
        SIGNAL,
        [{"node_name": "age", "value": 70, "datatype": "number"}],
    )
    first = client.post("/api/active-kb", json={"path": KB_A})
    second = client.post("/api/active-kb", json={"path": KB_A_V2})
    assert first.json()["kb_id"] != second.json()["kb_id"]
    assert second.json()["kb_id"] == kb_id(KB_A_V2)
    assert load_assignment_cache(KB_A, PATIENT, SIGNAL)["assignments"][0]["value"] == 70
    assert load_assignment_cache(KB_A_V2, PATIENT, SIGNAL) is None


def test_legacy_results_without_kb_id_load_when_attributable_else_stay_hidden(
    tmp_path: Path, monkeypatch,
) -> None:
    from app import patient_assignment_cache, reasoning_cache
    from symptom_detection import rule_cache

    monkeypatch.setattr(patient_assignment_cache, "CACHE_DIR", tmp_path / "assignment")
    monkeypatch.setattr(rule_cache, "CACHE_DIR", tmp_path / "rules")
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", tmp_path / "reasoning")
    clear_rule_cache()
    clear_reasoning_cache()

    known = (
        tmp_path / "assignment" / PATIENT / "uploaded" / "demo" / "rec.json"
    )
    known.parent.mkdir(parents=True, exist_ok=True)
    known.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "graph_path": KB_A,
                "patient_id": PATIENT,
                "signal_id": SIGNAL,
                "assignments": [{"node_name": "age", "value": 62}],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_assignment_cache(KB_A, PATIENT, SIGNAL, allow_legacy=True)
    assert loaded is not None
    assert loaded["assignments"][0]["value"] == 62
    assert loaded.get("legacy") is True
    assert load_assignment_cache(KB_A, PATIENT, SIGNAL) is None
    assert known.is_file()
    assert load_assignment_cache(KB_B, PATIENT, SIGNAL) is None
    assert known.is_file()

    hidden_signal = "uploaded:demo/other"
    hidden = (
        tmp_path / "assignment" / PATIENT / "uploaded" / "demo" / "other.json"
    )
    hidden.parent.mkdir(parents=True, exist_ok=True)
    hidden.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "patient_id": PATIENT,
                "signal_id": hidden_signal,
                "assignments": [{"node_name": "age", "value": 99}],
            }
        ),
        encoding="utf-8",
    )
    assert load_assignment_cache(KB_A, PATIENT, hidden_signal) is None
    assert hidden.is_file()

    rule_payload = {
        "cache_version": RULE_CACHE_VERSION,
        "kb_id": kb_id(KB_A),
        "graph_path": KB_A,
        "snapshots": {
            "0": {"rules": {"satisfied_rules": ["legacy"]}, "slot_index": 0},
        },
        "covered_ranges": [[0, 400]],
        "referenced_r_peaks": [100],
        "graph_mtime": 3.0,
        "patient_values_key": "",
    }
    legacy_rule = (
        tmp_path / "rules" / PATIENT / STRATEGY / "uploaded" / "demo" / "rec.pkl"
    )
    legacy_rule.parent.mkdir(parents=True, exist_ok=True)
    legacy_rule.write_bytes(pickle.dumps(rule_payload))
    restored_rule = get_rule_cache(SIGNAL, KB_A, 3.0, None, STRATEGY, patient_id=PATIENT)
    assert restored_rule.store.lookup(0) is None
    assert legacy_rule.is_file()

    hidden_rule = (
        tmp_path / "rules" / PATIENT / STRATEGY / "uploaded" / "demo" / "other.pkl"
    )
    hidden_rule.parent.mkdir(parents=True, exist_ok=True)
    hidden_rule.write_bytes(
        pickle.dumps(
            {
                "cache_version": RULE_CACHE_VERSION,
                "snapshots": {"0": {"rules": {"satisfied_rules": ["x"]}}},
            }
        )
    )
    hidden_loaded = get_rule_cache(
        hidden_signal, KB_A, 3.0, None, STRATEGY, patient_id=PATIENT,
    )
    assert hidden_loaded.store.lookup(0) is None
    assert hidden_rule.is_file()
