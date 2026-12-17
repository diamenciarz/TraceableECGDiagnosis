"""Case B item 9: ``large_st_deviation_score`` on the REAL case B data.

Inputs are the committed real files (``tests/fixtures/caseB/real``): the 45
verbatim engine rows + 11 beats of case B's rules stage and the case B KB. The
rows are re-evaluated by the real engine (``AnomalyDetector.evaluate_rules``
seeded with the stored leaf metrics) and fed through the real
``build_case_store`` / ``attach_case_reads``. No ``derive_rule_outputs``: the
engine emits the rule's per-beat output itself.

Real-data truth (spec item 9 acceptance): the 12 ST leads share beats 5, 6, 8, 9, 10,
so the score and the rule exist there; beats 0-4 and 7 have no score. The earlier
"0-4" was the engine's positional renumbering of the multi-lead formula output.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from reasoning.case_builder import (
    RULE_STATUS_FIRED,
    RULE_STATUS_NOT_EVALUABLE,
    RULE_STATUS_NOT_FIRED,
)
from reasoning.read_tools import inspect_diagnosis, inspect_rule
from tests.helpers import caseB_real
from tests.helpers.caseB_real import SCORE_RULE as RULE

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "caseB"
DIAGNOSIS = "large_ischemic_area_at_risk"
SCORED = [5, 6, 8, 9, 10]


@pytest.fixture(scope="module")
def engine_rows():
    return caseB_real.engine_rows()


@pytest.fixture(scope="module")
def case(engine_rows):
    return caseB_real.build_case(engine_rows)


def test_engine_emits_the_rule_value_on_the_joined_beats(engine_rows):
    stored = {row["rule_name"]: row for row in caseB_real.verbatim_rows()}
    assert stored[RULE]["value"] == [] and stored[RULE]["beat_ids"] == []  # pre-fix engine row
    row = next(r for r in engine_rows if r["rule_name"] == RULE)
    assert row["value"] == [True] * 5 and row["beat_ids"] == SCORED
    assert row["satisfied"] is True
    score = row["triggered_symptoms"][0]
    assert score["node_name"] == "st_deviation_score_12_lead"
    assert score["beat_ids"] == SCORED
    assert min(score["value"]) == pytest.approx(33.87, abs=1e-2)
    assert max(score["value"]) == pytest.approx(40.532, abs=1e-3)
    # every other engine row is identical to the stored one
    for other in engine_rows:
        if other["rule_name"] != RULE:
            assert (other["value"], other["beat_ids"]) == (
                stored[other["rule_name"]]["value"],
                stored[other["rule_name"]]["beat_ids"],
            ), other["rule_name"]


def test_large_st_deviation_score_is_fired_where_the_score_exists(case):
    meta = case["evaluability"]["rules"][RULE]
    assert meta["status"] == RULE_STATUS_FIRED
    assert meta["evaluable_ordinals"] == SCORED
    assert meta["analysable_beats"] == 5
    frozen = case["reads"]["rules"][RULE]
    assert frozen["outputs"] == {str(beat): True for beat in SCORED}  # nothing invented elsewhere
    assert frozen["status"] == RULE_STATUS_FIRED


def test_inspect_rule_and_inspect_diagnosis_agree(case):
    rule = json.loads(inspect_rule(case, RULE))
    assert rule["status"] == RULE_STATUS_FIRED
    assert rule["output_runs"] == "beats 5-6 true, 8-10 true; 0-4, 7 not evaluable"
    row = json.loads(inspect_diagnosis(case, [DIAGNOSIS]))["diagnoses"][0]
    assert row["scope"] == "active beats 5-6,8-10 (5/5 analysable)"
    assert "no beats" not in json.dumps(row["rules"])
    assert row["math_status"] == "present"
    (rule_row,) = row["rules"]
    assert rule_row["ref"] == f"rule:{RULE}@all"
    assert rule_row["status"] == RULE_STATUS_FIRED
    assert rule_row["output_runs"] == rule["output_runs"]


def test_st_elevation_mi_pattern_stays_not_evaluable(case):
    meta = case["evaluability"]["rules"]["st_elevation_mi_pattern"]
    assert meta["status"] == RULE_STATUS_NOT_EVALUABLE  # chest_pain unmapped
    assert meta["evaluable_ordinals"] == []
    assert json.loads(inspect_rule(case, "st_elevation_mi_pattern"))["status"] == "not evaluable"


def test_before_after_status_snapshot_of_all_45_rules(case):
    pinned = json.loads((FIXTURES / "st_deviation_status_snapshot.json").read_text(encoding="utf-8"))
    before, after = pinned["before_master_8814e9c"], pinned["after"]
    assert len(before) == len(after) == 45
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {RULE}
    assert before[RULE]["status"] == RULE_STATUS_NOT_EVALUABLE and before[RULE]["analysable_beats"] == 0
    assert after[RULE] == {
        "status": RULE_STATUS_FIRED,
        "analysable_beats": 5,
        "evaluable_ordinals": SCORED,
    }
    # the real builder over the real engine rows reproduces the pinned "after"
    assert caseB_real.status_snapshot(case) == after


def test_fall_through_ignores_a_component_lead_that_is_not_a_formula_input(engine_rows):
    """Pins the fall-through intersection (``_formula_input_ecg_traces``).

    The rule row has no per-beat output (``value []``), so evaluability falls
    through to the traces. The formula reads only ``st_deviation_score_12_lead``;
    lead V6 has no value on beat 8, but V6 is a child of the score, not a formula
    input, so beat 8 stays evaluable. Intersecting every traced ECG node would drop it.
    """
    rows = copy.deepcopy(engine_rows)
    row = next(r for r in rows if r["rule_name"] == RULE)
    row["value"], row["beat_ids"] = [], []
    score = row["triggered_symptoms"][0]
    v6 = next(c for c in score["components"] if c["node_name"] == "ST_deviation_J_point_lead_V6")
    keep = [i for i, beat in enumerate(v6["beat_ids"]) if beat != 8]
    v6["value"] = [v6["value"][i] for i in keep]
    v6["beat_ids"] = [v6["beat_ids"][i] for i in keep]
    assert 8 not in v6["beat_ids"] and 8 in score["beat_ids"]

    meta = caseB_real.build_case(rows, reads=False)["evaluability"]["rules"][RULE]
    assert meta["evaluable_ordinals"] == SCORED
    assert meta["status"] == RULE_STATUS_FIRED


def test_fall_through_keeps_not_evaluable_when_the_formula_input_is_absent(engine_rows):
    rows = copy.deepcopy(engine_rows)
    row = next(r for r in rows if r["rule_name"] == RULE)
    row["value"], row["beat_ids"], row["satisfied"] = [], [], False
    row["triggered_symptoms"][0]["value"] = [None] * 5
    meta = caseB_real.build_case(rows, reads=False)["evaluability"]["rules"][RULE]
    assert meta["status"] == RULE_STATUS_NOT_EVALUABLE
    assert meta["evaluable_ordinals"] == []
