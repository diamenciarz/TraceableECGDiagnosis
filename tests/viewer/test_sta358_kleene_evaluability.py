"""STA-358: Kleene 3VL so an OR can fire when another lead is missing."""

from __future__ import annotations

import networkx as nx
import numpy as np

from reasoning.case_builder import build_case_store
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.provenance import SymptomEvaluation


def _ir(n_beats: int = 3):
    return type("IR", (), {"beats": [object()] * n_beats})()


def _edge(graph: nx.DiGraph, src: str, dst: str, relationship: str) -> None:
    graph.add_edge(src, dst, relationship=relationship, relation=relationship)


def _install_ecg(detector: AnomalyDetector, specs: dict[str, tuple[list, list]]) -> None:
    def fake(name, *_args, **_kwargs):
        if name not in specs:
            raise AssertionError(name)
        values, beats = specs[name]
        if all(isinstance(item, bool) for item in values):
            array = np.asarray(values, dtype=bool)
        else:
            array = np.array(values, dtype=object)
        beat_ids = np.asarray(beats, dtype=int)
        return SymptomEvaluation(
            node_name=name,
            value=array,
            indexes=np.array([], dtype=int),
            trace={
                "node_name": name,
                "source": "formula",
                "value": list(values),
                "beat_ids": beat_ids.tolist(),
            },
            beat_ids=beat_ids,
        )

    detector._evaluate_symptom = fake  # type: ignore[method-assign]


def _graph(formula: str) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("lead_a", type="ECG", formula="1 > 0")
    graph.add_node("lead_b", type="ECG", formula="1 > 0")
    graph.add_node("pattern", type="Rule", formula=formula)
    graph.add_node("Dx", type="Diagnosis")
    _edge(graph, "lead_a", "pattern", "triggers")
    _edge(graph, "lead_b", "pattern", "triggers")
    _edge(graph, "pattern", "Dx", "results_in")
    return graph


def _eval_pattern(formula: str, specs: dict[str, tuple[list, list]], n_beats: int = 3) -> dict:
    detector = AnomalyDetector(_graph(formula))
    _install_ecg(detector, specs)
    result = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=_ir(n_beats),
        include_trace=True,
    )
    return next(item for item in result["trace"]["rules"] if item["rule_name"] == "pattern")


def test_or_true_clause_and_missing_lead_is_true():
    rule = _eval_pattern(
        "lead_a or lead_b",
        {
            "lead_a": ([True], [0]),
            "lead_b": ([], []),
        },
        n_beats=1,
    )
    assert rule["value"] == [True]
    assert rule.get("missing_beat_ids") in (None, [])
    assert rule["unavailable"] is False


def test_or_false_clause_and_missing_lead_is_missing():
    rule = _eval_pattern(
        "lead_a or lead_b",
        {
            "lead_a": ([False], [0]),
            "lead_b": ([], []),
        },
        n_beats=1,
    )
    assert rule["value"] == [None]
    assert rule["missing_beat_ids"] == [0]
    assert rule["unavailable"] is False


def test_and_false_clause_and_missing_lead_is_false():
    rule = _eval_pattern(
        "lead_a and lead_b",
        {
            "lead_a": ([False], [0]),
            "lead_b": ([], []),
        },
        n_beats=1,
    )
    assert rule["value"] == [False]
    assert rule.get("missing_beat_ids") in (None, [])
    assert rule["unavailable"] is False


def test_and_true_clause_and_missing_lead_is_missing():
    rule = _eval_pattern(
        "lead_a and lead_b",
        {
            "lead_a": ([True], [0]),
            "lead_b": ([], []),
        },
        n_beats=1,
    )
    assert rule["value"] == [None]
    assert rule["missing_beat_ids"] == [0]
    assert rule["unavailable"] is False


def test_or_rule_evaluable_count_rises_across_three_beats():
    """Old intersection kept only the beat present on every lead (1 of 3)."""
    rule = _eval_pattern(
        "lead_a or lead_b",
        {
            "lead_a": ([True, False, False], [0, 1, 2]),
            "lead_b": ([False], [2]),
        },
    )
    assert rule["beat_ids"] == [0, 1, 2]
    assert rule["value"] == [True, None, False]
    assert rule["missing_beat_ids"] == [1]
    evaluable = [beat for beat, value in zip(rule["beat_ids"], rule["value"]) if value is not None]
    assert evaluable == [0, 2]

    graph = _graph("lead_a or lead_b")
    case = build_case_store(
        graph,
        visualization=[
            {
                "rule_name": "pattern",
                "satisfied": True,
                "resulting_diagnoses": ["Dx"],
                "value": rule["value"],
                "beat_ids": rule["beat_ids"],
                "missing_beat_ids": rule["missing_beat_ids"],
                "formula": "lead_a or lead_b",
                "triggered_symptoms": [
                    {
                        "node_name": "lead_a",
                        "value": [True, False, False],
                        "beat_ids": [0, 1, 2],
                        "components": [],
                    },
                    {
                        "node_name": "lead_b",
                        "value": [False],
                        "beat_ids": [2],
                        "components": [],
                    },
                ],
            }
        ],
        beats=[
            {"ordinal": 0, "r_peak_sample": 100, "time_s": 0.2},
            {"ordinal": 1, "r_peak_sample": 200, "time_s": 0.4},
            {"ordinal": 2, "r_peak_sample": 300, "time_s": 0.6},
        ],
    )
    meta = case["evaluability"]["rules"]["pattern"]
    assert meta["analysable_beats"] == 2
    assert meta["evaluable_ordinals"] == [0, 2]
