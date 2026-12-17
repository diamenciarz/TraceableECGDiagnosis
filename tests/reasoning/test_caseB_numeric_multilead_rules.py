"""Case B: every rule that depends on a numeric formula over more than one lead.

The MF2a engine change keeps the joined beat ids of a numeric multi-lead formula.
This pins the exact set of the 45 case B rules that depend on such a formula
(directly or through a derived ECG feature) with each one's before / after status,
and shows that nothing else in the 45 rules' traces moved. Table:
``docs/specs/caseB-fixes/beat-id-alignment.md``.

before = master ``8814e9cc`` code over the 45 verbatim stored rows
(``st_deviation_status_snapshot.json``); after = this branch over the rows the
fixed engine re-evaluates (``tests/helpers/caseB_real.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers import caseB_real

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "caseB"

# rule -> (numeric multi-lead formula it depends on, number of leads under it)
NUMERIC_MULTILEAD_RULES = {
    "large_st_deviation_score": ("st_deviation_score_12_lead", 12),
    "lbbb_mi_score": ("lbbb_mi_score", 8),
    "lbbb_mi_score_support": ("lbbb_mi_score", 8),
    "rule_mi_during_lbbb_suspected": ("lbbb_mi_score", 8),
}
CHANGED = {"large_st_deviation_score"}
FIRED = "fired"


def _leads(trace: dict[str, Any], acc: set[str]) -> set[str]:
    if trace.get("source") in ("metric", "script"):
        acc.add(str(trace.get("lead") or trace["node_name"]))
    for child in trace.get("components") or []:
        _leads(child, acc)
    return acc


def _numeric(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    items = [v for v in value if v is not None]
    return bool(items) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in items)


def _numeric_multilead(row: dict[str, Any]) -> dict[str, int]:
    """formula name -> lead count, for every numeric formula over >1 lead in the row's tree (the row included)."""
    found: dict[str, int] = {}

    def walk(trace: dict[str, Any]) -> None:
        children = trace.get("components") or []
        leads = _leads(trace, set())
        if children and len(leads) > 1 and _numeric(trace.get("value")):
            found[trace["node_name"]] = len(leads)
        for child in children:
            walk(child)

    own = {"node_name": row["rule_name"], "value": row["value"], "components": row["triggered_symptoms"]}
    walk(own)
    return found


def _flatten(row: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    out: dict[str, tuple[Any, Any]] = {}

    def walk(trace: dict[str, Any]) -> None:
        out[trace["node_name"]] = (trace.get("beat_ids"), trace.get("value"))
        for child in trace.get("components") or []:
            walk(child)

    for trace in row["triggered_symptoms"]:
        walk(trace)
    return out


@pytest.fixture(scope="module")
def stored_rows():
    return caseB_real.verbatim_rows()


@pytest.fixture(scope="module")
def engine_rows():
    return caseB_real.engine_rows()


@pytest.fixture(scope="module")
def after(engine_rows):
    return caseB_real.status_snapshot(caseB_real.build_case(engine_rows, reads=False))


@pytest.fixture(scope="module")
def before():
    pinned = json.loads((FIXTURES / "st_deviation_status_snapshot.json").read_text(encoding="utf-8"))
    return pinned["before_master_8814e9c"]


def test_exact_list_of_numeric_multilead_rules(stored_rows):
    assert len(stored_rows) == 45
    found = {}
    for row in stored_rows:
        formulas = _numeric_multilead(row)
        if formulas:
            found[row["rule_name"]] = formulas
    assert {rule: set(f) for rule, f in found.items()} == {
        rule: {formula} for rule, (formula, _) in NUMERIC_MULTILEAD_RULES.items()
    }
    for rule, (formula, leads) in NUMERIC_MULTILEAD_RULES.items():
        assert found[rule][formula] == leads, rule


def test_before_after_status_of_each_numeric_multilead_rule(before, after):
    pinned = {
        "large_st_deviation_score": (("not_evaluable", []), (FIRED, [5, 6, 8, 9, 10])),
        "lbbb_mi_score": ((FIRED, [5]), (FIRED, [5])),
        "lbbb_mi_score_support": ((FIRED, [5]), (FIRED, [5])),
        "rule_mi_during_lbbb_suspected": ((FIRED, [5]), (FIRED, [5])),
    }
    assert set(pinned) == set(NUMERIC_MULTILEAD_RULES)
    for rule, ((b_status, b_beats), (a_status, a_beats)) in pinned.items():
        assert (before[rule]["status"], before[rule]["evaluable_ordinals"]) == (b_status, b_beats), rule
        assert (after[rule]["status"], after[rule]["evaluable_ordinals"]) == (a_status, a_beats), rule
        assert after[rule]["analysable_beats"] == len(a_beats), rule
    changed = {rule for rule in NUMERIC_MULTILEAD_RULES if before[rule] != after[rule]}
    assert changed == CHANGED


def test_no_node_of_any_of_the_45_rules_changed_except_the_score(stored_rows, engine_rows):
    """Not a sample: every node of every rule's trace, and every rule row."""
    assert [r["rule_name"] for r in engine_rows] == [r["rule_name"] for r in stored_rows]
    moved: list[tuple[str, str]] = []
    for old, new in zip(stored_rows, engine_rows):
        for field in ("value", "beat_ids", "satisfied"):
            if old.get(field) != new.get(field):
                moved.append((old["rule_name"], f"row.{field}"))
        old_nodes, new_nodes = _flatten(old), _flatten(new)
        assert set(old_nodes) == set(new_nodes), old["rule_name"]
        for name in old_nodes:
            if old_nodes[name] != new_nodes[name]:
                moved.append((old["rule_name"], name))
    assert sorted(moved) == [
        ("large_st_deviation_score", "row.beat_ids"),
        ("large_st_deviation_score", "row.satisfied"),
        ("large_st_deviation_score", "row.value"),
        ("large_st_deviation_score", "st_deviation_score_12_lead"),
    ]


def test_status_of_all_45_rules_changes_only_for_the_score(before, after):
    assert set(before) == set(after) and len(after) == 45
    assert {rule for rule in before if before[rule] != after[rule]} == CHANGED
