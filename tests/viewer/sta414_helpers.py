"""Shared STA-414 fixtures. Both live-window and evaluate tests use these."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _isolate_caches(tmp_path: Path, monkeypatch) -> None:
    """Point delineation, rule, and reasoning caches at this test's tmp dir."""
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod
    from app import reasoning_cache as reason_mod
    from symptom_detection.delineation_cache import clear_cache
    from symptom_detection.rule_cache import clear_rule_cache

    root = tmp_path / "sta414-cache"
    monkeypatch.setattr(delin_mod, "CACHE_DIR", root / "delineation")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", root / "rules")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", root / "reasoning")
    clear_cache()
    clear_rule_cache()


def _firing_graph(folder: Path, *, name: str = "tiny.graphml") -> Path:
    """ECG formula, the rule it feeds, and a diagnosis. ``r_ii >= 0`` is true on 089d."""
    graph = nx.DiGraph()
    graph.add_node(
        "r_ii",
        type="ECG",
        ecg_feature="{'name': 'r_amplitude', 'lead': 'II'}",
    )
    graph.add_node("beat_ok", type="ECG", formula="r_ii >= 0", lead_scope="derived")
    graph.add_node("fired", type="Rule", formula="beat_ok")
    graph.add_node("Dx", type="Diagnosis")
    graph.add_node("Other", type="Diagnosis")
    graph.add_edge("r_ii", "beat_ok", relationship="triggers")
    graph.add_edge("beat_ok", "fired", relationship="triggers")
    graph.add_edge("fired", "Dx", relationship="results_in")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    nx.write_graphml(graph, path)
    return path


def _write_recording(uploaded_root: Path, *, dataset: str, name: str, fs: int, n_samples: int) -> str:
    folder = uploaded_root / dataset / name
    folder.mkdir(parents=True)
    np.save(folder / "signal.npy", np.zeros((len(LEADS), n_samples), dtype=np.float32))
    label = {"fs": fs, "channels": LEADS, "record_id": name}
    (folder / "label.json").write_text(json.dumps(label), encoding="utf-8")
    return f"uploaded:{dataset}/{name}"
