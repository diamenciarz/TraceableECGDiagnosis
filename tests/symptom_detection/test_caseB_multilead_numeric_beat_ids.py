"""Case B item 9 (engine): a numeric multi-lead formula keeps its joined beat ids.

Real data: ``tests/fixtures/caseB/real/caseB_rules_stage.json`` holds the 12
``ST_deviation_J_point_lead_*`` component rows of case B (verbatim engine output)
and ``kb160701_Graph.graphml`` the KB. The 12 leads share beats 5,6,8,9,10; the
score ``st_deviation_score_12_lead`` is their abs sum on those beats. Before the fix
the engine dropped the joined ids for a numeric multi-lead formula, so the rule
``large_st_deviation_score`` could not align and stored ``value []``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.provenance import SymptomEvaluation

REAL = Path(__file__).resolve().parents[1] / "fixtures" / "caseB" / "real"
SCORE = "st_deviation_score_12_lead"
RULE = "large_st_deviation_score"


def _rows() -> dict:
    return json.loads((REAL / "caseB_rules_stage.json").read_text(encoding="utf-8"))


def _score_trace() -> dict:
    rule = next(r for r in _rows()["visualization"] if r["rule_name"] == RULE)
    return rule["triggered_symptoms"][0]


def _detector_and_cache():
    detector = AnomalyDetector.from_graphml(REAL / "kb160701_Graph.graphml")
    cache = {}
    for comp in _score_trace()["components"]:
        cache[comp["node_name"]] = SymptomEvaluation(
            comp["node_name"],
            np.asarray(comp["value"], dtype=float),
            np.asarray(comp["indexes"]["points"], dtype=int),
            dict(comp),
            beat_ids=np.asarray(comp["beat_ids"], dtype=int),
        )
    return detector, cache


def test_numeric_multilead_score_keeps_joined_beat_ids():
    detector, cache = _detector_and_cache()
    score = detector._evaluate_symptom(SCORE, {}, 250, None, _cache=cache)
    assert score.beat_ids.tolist() == [5, 6, 8, 9, 10]
    assert score.trace["beat_ids"] == [5, 6, 8, 9, 10]
    assert score.trace["output_index_strategy"] == "omitted_multilead"
    # the stored score values, in order, on exactly those beats
    assert np.asarray(score.value).tolist() == pytest.approx(_score_trace()["value"])


def test_rule_over_the_score_emits_a_value_on_the_joined_beats():
    detector, cache = _detector_and_cache()
    score = detector._evaluate_symptom(SCORE, {}, 250, None, _cache=cache)
    values, _idx, beat_ids, error = detector._eval_rule_formula(
        "st_deviation_score_12_lead > 12", {SCORE: score}, RULE, {}
    )
    assert error == ""
    assert np.asarray(values).tolist() == [True] * 5
    assert beat_ids.tolist() == [5, 6, 8, 9, 10]
