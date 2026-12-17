"""A straddling 10 s view reads both overlapped slots in one reasoning run."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np

from symptom_detection.delineation_cache import clear_cache, get_cache
from app.reasoning_cache import clear_reasoning_cache
from symptom_detection.rule_cache import (
    clear_rule_cache,
    get_rule_cache,
    run_key_from_graph_path,
    save_rule_cache,
)
from symptom_detection.signal_eval import append_only_cache_kwargs
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord


def test_straddling_window_reads_both_slots_in_one_run(tmp_path: Path, monkeypatch) -> None:
    from symptom_detection import delineation_cache as delin_mod
    from app import reasoning_cache as reason_mod
    from symptom_detection import rule_cache as rule_mod
    from app.evaluation_service import run_reasoning
    from reasoning.harness import ScriptedChatModel, zero_beat_idle_script
    from symptom_detection.signal_eval import scripts_hash_for_graph

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "generated" / "delineation")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "generated" / "rules")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "generated" / "reasoning")
    clear_cache()
    clear_rule_cache()
    clear_reasoning_cache()

    uploaded = tmp_path / "uploaded" / "slotset" / "rec1"
    uploaded.mkdir(parents=True)
    graph_root = tmp_path / "graphs"
    graph_root.mkdir()
    (tmp_path / "signals").mkdir()
    n_samples = 2000
    fs = 100
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    label = {"fs": fs, "channels": leads, "record_id": "rec1"}
    (uploaded / "label.json").write_text(json.dumps(label), encoding="utf-8")
    npy = uploaded / "signal.npy"
    np.save(npy, np.zeros((12, n_samples), dtype=np.float64))
    graph = nx.DiGraph()
    graph.add_node("DxNode", type="Diagnosis")
    graph_path = graph_root / "tiny.graphml"
    nx.write_graphml(graph, graph_path)

    signal_id = "uploaded:slotset/rec1"
    graph_rel = "tiny.graphml"

    class _Delineator:
        def delineate(self, _payload):
            raise AssertionError("delineation is already cached")

    monkeypatch.setattr(
        "symptom_detection.signal_eval.get_delineator",
        lambda _strategy=None: (_Delineator(), "FakeStrategy"),
    )
    monkeypatch.setattr(
        "symptom_detection.signal_eval.rule_patient", lambda *_args, **_kwargs: ("", {})
    )

    stamp = append_only_cache_kwargs(npy, fs)
    cache = get_cache(
        signal_id,
        "FakeStrategy",
        source_mtime=float(npy.stat().st_mtime),
        n_samples=n_samples,
        **stamp,
    )
    cache.covered_ranges = [(0, n_samples)]
    cache.beats = [
        HeartbeatRecord(0, BeatBoundary(0, 200), {"II": {"R_peaks": 100}}),
        HeartbeatRecord(1, BeatBoundary(1000, 1300), {"II": {"R_peaks": 1100}}),
    ]
    cache.source_mtime = float(npy.stat().st_mtime)
    cache.n_samples = n_samples
    scripts_hash = scripts_hash_for_graph(graph_path)
    entry = get_rule_cache(
        signal_id,
        graph_rel,
        float(graph_path.stat().st_mtime),
        cache,
        "FakeStrategy",
        scripts_hash=scripts_hash,
    )
    entry.store.store(
        0,
        {
            "visualization": [
                {
                    "rule_name": "plain_rule",
                    "satisfied": True,
                    "resulting_diagnoses": ["DxNode"],
                    "value": [True],
                    "beat_ids": [0],
                    "triggered_symptoms": [],
                }
            ]
        },
        0,
        1000,
        [100],
    )
    save_rule_cache(signal_id, run_key_from_graph_path(graph_rel), entry)

    calls: list[int] = []

    def fake_evaluate(self, *args, **kwargs):
        calls.append(1)
        return {
            "satisfied_rules": ["plain_rule"],
            "triggered_symptoms": [],
            "resulting_diagnoses": ["DxNode"],
            "trace": {
                "rules": [
                    {
                        "rule_name": "plain_rule",
                        "satisfied": True,
                        "resulting_diagnoses": ["DxNode"],
                        "value": [True],
                        "beat_ids": [0],
                        "triggered_symptoms": [],
                    }
                ]
            },
        }

    runs = tmp_path / "reasoning_runs"
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr(
        "app.reasoning_service.LLM_FACTORY",
        lambda: ScriptedChatModel(responses=list(zero_beat_idle_script())),
    )
    monkeypatch.setattr(
        "symptom_detection.AnomalyDetector.AnomalyDetector.evaluate_rules",
        fake_evaluate,
    )

    result = run_reasoning(
        graph_relative_path=graph_rel,
        signal_id=signal_id,
        graph_root=graph_root,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        agent_name="V10",
        origin="app",
        delineation_strategy="FakeStrategy",
        slot_range="500-1500",
    )
    case = result["case"]
    index = case.get("beat_index") if isinstance(case.get("beat_index"), dict) else {}
    peaks = {int(peak) for peak in (index.get("peak_to_ordinal") or {})}
    assert peaks == {100, 1100}
    assert set(index.get("slot_indexes") or []) == {0, 1}
    assert calls == [1]
    assert entry.store.lookup(1) is not None
