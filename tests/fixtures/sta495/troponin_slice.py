"""STA-495 graph slice: build 3's troponin-gated STEMI formulas on real node names.

``rule_stemi = rule_acute_myocardial_infarction and two_contiguous_st_elevations`` and
``rule_acute_myocardial_infarction = (troponin_above_99th_percentile_url and
troponin_rising_or_falling) and mi_evidence_feature``. ``mi_evidence_feature`` is
driven by the ``acute_ischemic_symptoms`` Patient leaf so it does not depend on an
unverified OR short-circuit. The build 3 graph itself is not committed in this
repo, so this is the formula slice, written by code (no hand-edited graphml).
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

ABOVE = "troponin_above_99th_percentile_url"
RISE = "troponin_rising_or_falling"
SYMPTOMS = "acute_ischemic_symptoms"
BEATS = 3


def build_graph() -> nx.DiGraph:
    g = nx.DiGraph()
    for name in (ABOVE, RISE, SYMPTOMS):
        g.add_node(name, type="Patient", datatype="bool", subject_key=name, label=name.replace("_", " "))
    g.add_node("st_elevation_feature", type="ECG", datatype="float", label="ST elevation")
    g.add_node("two_contiguous_st_elevations", type="Rule", formula="st_elevation_feature > 0",
               label="two contiguous ST elevations")
    g.add_node("mi_evidence_feature", type="Rule", formula=SYMPTOMS, label="MI evidence")
    g.add_node("rule_acute_myocardial_infarction", type="Rule",
               formula=f"({ABOVE} and {RISE}) and mi_evidence_feature", label="rule_acute_myocardial_infarction")
    g.add_node("rule_stemi", type="Rule",
               formula="rule_acute_myocardial_infarction and two_contiguous_st_elevations", label="rule_stemi")
    g.add_node("acute_myocardial_infarction", type="Diagnosis", label="Acute myocardial infarction")
    g.add_node("stemi", type="Diagnosis", label="STEMI")
    for src, dst in (
        (ABOVE, "rule_acute_myocardial_infarction"),
        (RISE, "rule_acute_myocardial_infarction"),
        (SYMPTOMS, "mi_evidence_feature"),
        ("mi_evidence_feature", "rule_acute_myocardial_infarction"),
        ("st_elevation_feature", "two_contiguous_st_elevations"),
        ("rule_acute_myocardial_infarction", "rule_stemi"),
        ("two_contiguous_st_elevations", "rule_stemi"),
    ):
        g.add_edge(src, dst, relationship="triggers", relation="triggers")
    g.add_edge("rule_acute_myocardial_infarction", "acute_myocardial_infarction", relationship="results_in", relation="results_in")
    g.add_edge("rule_stemi", "stemi", relationship="results_in", relation="results_in")
    return g


def write_graph(path: Path) -> Path:
    nx.write_graphml(build_graph(), path)
    return path


def evaluate(graph_path: Path, patient_values: dict[str, Any]) -> list[dict[str, Any]]:
    """Real ``AnomalyDetector.evaluate_rules`` over the slice; the ST leaf is seeded as elevated."""
    from symptom_detection.AnomalyDetector import AnomalyDetector
    from symptom_detection.provenance import SymptomEvaluation

    detector = AnomalyDetector.from_graphml(graph_path)
    trace = {"node_name": "st_elevation_feature", "source": "metric", "value": [1.0] * BEATS, "indexes": {}}
    cache = {
        "st_elevation_feature": SymptomEvaluation(
            "st_elevation_feature",
            np.asarray([1.0] * BEATS, dtype=float),
            np.asarray([], dtype=int),
            trace,
            beat_ids=np.arange(BEATS, dtype=int),
        )
    }
    detector._resolve_ir = lambda *a, **k: types.SimpleNamespace(beats=list(range(BEATS)))
    result = detector.evaluate_rules({}, 250, None, include_trace=True, subject=dict(patient_values), _cache=cache)
    return list(result["trace"]["rules"])
