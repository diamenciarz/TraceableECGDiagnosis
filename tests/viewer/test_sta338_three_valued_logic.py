"""STA-338: Kleene short-circuit in patient and rule formulas plus cache versioning."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from pathlib import Path

from app.cache_keys import build_rule_inputs, rule_key_hash
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.graph_loading import load_graphml
from symptom_detection.kleene_logic import (
    RULE_LOGIC_VERSION,
    kleene_and_scalar,
    kleene_not_scalar,
    kleene_or_scalar,
)


def _ir(n_beats: int = 1):
    return type("IR", (), {"beats": [object()] * n_beats})()


def test_kleene_not_missing_is_missing():
    assert kleene_not_scalar(None) is None


def test_rule_logic_version_in_cache_key():
    base = dict(
        values_key="vk",
        kb_hash="kb",
        scripts_hash="sh",
        delineation_key="dk",
        strategy="NeurokitDwt",
    )
    legacy = rule_key_hash(build_rule_inputs(**base, rule_logic_version="0"))
    current = rule_key_hash(build_rule_inputs(**base))
    assert legacy != current
    assert build_rule_inputs(**base)["rule_logic_version"] == str(RULE_LOGIC_VERSION)

def test_reinfarction_rule_decides_when_one_troponin_field_missing():
    graph = nx.DiGraph()
    for node, formula in (
        ("acute_mi_after_prior_mi", ""),
        ("prior_incident_or_recurrent_mi", ""),
        ("days_since_prior_mi", ""),
        ("stable_or_falling_troponin_after_prior_mi", ""),
        ("troponin_rise_gt_20_after_prior_mi", ""),
    ):
        graph.add_node(
            node,
            type="Patient",
            datatype="bool" if node != "days_since_prior_mi" else "number",
            subject_key=node,
        )
    graph.add_node(
        "rule_reinfarction",
        type="Rule",
        formula=(
            "acute_mi_after_prior_mi and prior_incident_or_recurrent_mi and "
            "days_since_prior_mi <= 28 and "
            "(not stable_or_falling_troponin_after_prior_mi or troponin_rise_gt_20_after_prior_mi)"
        ),
    )
    graph.add_node("reinfarction", type="Diagnosis")
    graph.add_edge("rule_reinfarction", "reinfarction", relationship="results_in")
    for src in (
        "acute_mi_after_prior_mi",
        "prior_incident_or_recurrent_mi",
        "days_since_prior_mi",
        "stable_or_falling_troponin_after_prior_mi",
        "troponin_rise_gt_20_after_prior_mi",
    ):
        graph.add_edge(src, "rule_reinfarction", relationship="triggers")

    detector = AnomalyDetector(graph)
    always_ecg = np.zeros(10)
    subject = {
        "acute_mi_after_prior_mi": True,
        "prior_incident_or_recurrent_mi": True,
        "days_since_prior_mi": 10,
        "troponin_rise_gt_20_after_prior_mi": True,
    }
    hit = detector.evaluate_rules(
        {"II": always_ecg},
        fs=500,
        delineations=_ir(),
        subject=subject,
        include_trace=True,
    )
    assert "rule_reinfarction" in hit["satisfied_rules"]
    rule = next(item for item in hit["trace"]["rules"] if item["rule_name"] == "rule_reinfarction")
    assert rule["value"] is True


COMMITTED_KB = (
    Path(__file__).resolve().parents[2]
    / "data/graph_building/runs/run_20261028_175641/Graph.graphml"
)


def test_kleene_matches_classical_boolean_without_missing():
    for left in (True, False):
        for right in (True, False):
            assert kleene_and_scalar(left, right) == (left and right)
            assert kleene_or_scalar(left, right) == (left or right)
        assert kleene_not_scalar(left) == (not left)


def test_committed_kb_rule_formulas_evaluate_with_complete_scalar_context():
    """Regression: every rule formula runs without unknowns when inputs are scalar."""
    from graph_building.GraphBuilder import formula_variable_names

    graph = load_graphml(COMMITTED_KB)
    detector = AnomalyDetector(graph, script_root=COMMITTED_KB.parent)
    for node, attrs in graph.nodes(data=True):
        if attrs.get("type") != "Rule":
            continue
        formula = str(attrs.get("formula") or "").strip()
        if not formula:
            continue
        context = {
            name: (True, np.array([], dtype=int))
            for name in formula_variable_names(formula)
        }
        values, _indexes = detector.evaluate_formula(formula, context)
        assert values is not None
        if isinstance(values, np.ndarray) and values.dtype == object:
            assert not any(item is None for item in values.tolist())
