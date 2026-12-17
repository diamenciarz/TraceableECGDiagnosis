"""STA-495 scenario (b): a missing troponin becomes a high-relevance doctor question; answers fire STEMI."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from app.rerun_answers import apply_answers
from reasoning.case_builder import MATH_STATUS_PENDING, build_case_store, candidate_math_status
from reasoning.case_reads import attach_case_reads
from reasoning.report_render import render_code_sections
from tests.fixtures.sta495 import troponin_slice as slice_

CTX_VALUES = {slice_.SYMPTOMS: True}  # mi_evidence_feature is satisfied; no troponin line in the context


def _case(tmp_path: Path, values: dict):
    path = slice_.write_graph(tmp_path / "slice.graphml")
    rows = slice_.evaluate(path, values)
    graph = nx.read_graphml(path)
    beats = [{"ordinal": i} for i in range(slice_.BEATS)]
    case = build_case_store(graph, visualization=rows, beats=beats, labels={"patient_values": values})
    return graph, rows, attach_case_reads(case, graph, visualization=rows, beats=beats, labels={"patient_values": values})


def _dxs(question: dict) -> list[str]:
    return [d["diagnosis"] for d in question["diagnoses"]]


def _fired(rows: list[dict], name: str) -> bool:
    return any(r["rule_name"] == name and r.get("satisfied") for r in rows)


def test_unknown_troponin_is_a_high_relevance_question(tmp_path: Path) -> None:
    graph, rows, case = _case(tmp_path, dict(CTX_VALUES))
    assert not _fired(rows, "rule_stemi")
    assert candidate_math_status(case, "stemi") == MATH_STATUS_PENDING
    ledger = {"rows": {"stemi": {"status": "open"}}}
    sections = render_code_sections(case=case, ledger=ledger, graph=graph)
    questions = sections["questions_for_doctor"]["items"]
    stemi = {q["field"]: q for q in questions if "stemi" in _dxs(q)}
    assert set(stemi) >= {slice_.ABOVE, slice_.RISE}
    assert stemi[slice_.ABOVE]["relevance"] == stemi[slice_.RISE]["relevance"] == "high"
    assert "[high]" in sections["questions_for_doctor"]["body"]


def test_answers_fire_stemi_on_the_real_formulas(tmp_path: Path) -> None:
    mapped = dict(CTX_VALUES)
    values, stamp = apply_answers(mapped, {slice_.ABOVE: True, slice_.RISE: True})
    assert stamp["answered"] is True and set(stamp["answers_applied"]) == {slice_.ABOVE, slice_.RISE}
    _graph, rows, _case_store = _case(tmp_path, values)
    assert _fired(rows, "rule_stemi")


def test_one_yes_alone_does_not_fire(tmp_path: Path) -> None:
    values, _ = apply_answers(dict(CTX_VALUES), {slice_.ABOVE: True})
    _graph, rows, _c = _case(tmp_path, values)
    assert not _fired(rows, "rule_stemi")


def test_troponin_answers_are_yes_no_not_lab_rows() -> None:
    from app.case_session import _field_input

    for name in (slice_.ABOVE, slice_.RISE):
        assert _field_input(name, "bool") == {"kind": "node", "datatype": "bool"}
    # Other troponin-derived fields keep the lab row.
    assert _field_input("procedural_troponin_above_url", "bool")["kind"] == "lab"


def test_no_question_list_before_the_ecg_or_rules(tmp_path: Path) -> None:
    """Design: before delineation and the rule-only pass there are no targeted questions."""
    path = slice_.write_graph(tmp_path / "slice.graphml")
    graph = nx.read_graphml(path)
    values = dict(CTX_VALUES)
    # Mapping output only: patient values known, no beats, no rule rows.
    case = build_case_store(graph, visualization=[], beats=[], labels={"patient_values": values})
    case = attach_case_reads(case, graph, visualization=[], beats=[], labels={"patient_values": values})
    assert "troponin_rising_or_falling" in case["evaluability"]["patient_fields"]["missing"]  # the gap is known...
    sections = render_code_sections(case=case, ledger={"rows": {"stemi": {"status": "open"}}}, graph=graph)
    assert "questions_for_doctor" not in sections  # ...but nothing is asked yet

    # Rules ran but delineation is missing: still no questions.
    rows = slice_.evaluate(path, values)
    beats = [{"ordinal": i} for i in range(slice_.BEATS)]
    case = build_case_store(graph, visualization=rows, beats=beats, labels={"patient_values": values})
    case = attach_case_reads(case, graph, visualization=rows, beats=beats, labels={"patient_values": values})
    case["evaluability"] = {**case["evaluability"], "delineation_status": "no_qrs", "analysable_beats": 0}
    sections = render_code_sections(case=case, ledger={"rows": {"stemi": {"status": "open"}}}, graph=graph)
    assert "questions_for_doctor" not in sections


def test_after_rules_the_troponin_question_is_asked_with_its_fired_basis(tmp_path: Path) -> None:
    graph, _rows, case = _case(tmp_path, dict(CTX_VALUES))
    sections = render_code_sections(case=case, ledger={"rows": {"stemi": {"status": "open"}}}, graph=graph)
    items = [q for q in sections["questions_for_doctor"]["items"] if "stemi" in _dxs(q)]
    assert {q["field"] for q in items} == {slice_.ABOVE, slice_.RISE}
    assert all(q["relevance"] == "high" for q in items)
    assert "two_contiguous_st_elevations" in items[0]["basis_fired_rules"]  # from the ECG finding and fired rules


def _variant_case(tmp_path: Path, patient_leaves: list[str], formula: str, values: dict):
    """Slice graph plus one extra diagnosis ``dx_extra`` whose rule is ``formula`` (real engine)."""
    g = slice_.build_graph()
    for name in patient_leaves:
        g.add_node(name, type="Patient", datatype="bool", subject_key=name, label=name.replace("_", " "))
        g.add_edge(name, "rule_extra", relationship="triggers", relation="triggers")
    g.add_node("st_depression_rule", type="Rule", formula="st_elevation_feature < 0", label="ST depression")
    g.add_edge("st_elevation_feature", "st_depression_rule", relationship="triggers", relation="triggers")
    g.add_node("rule_extra", type="Rule", formula=formula, label="rule_extra")
    g.add_node("dx_extra", type="Diagnosis", label="Extra diagnosis")
    for src in ("two_contiguous_st_elevations", "st_depression_rule"):
        if src not in formula:
            continue
        g.add_edge(src, "rule_extra", relationship="triggers", relation="triggers")
    g.add_edge("rule_extra", "dx_extra", relationship="results_in", relation="results_in")
    path = tmp_path / "variant.graphml"
    nx.write_graphml(g, path)
    rows = slice_.evaluate(path, values)
    graph = nx.read_graphml(path)
    beats = [{"ordinal": i} for i in range(slice_.BEATS)]
    labels = {"patient_values": values}
    case = build_case_store(graph, visualization=rows, beats=beats, labels=labels)
    case = attach_case_reads(case, graph, visualization=rows, beats=beats, labels=labels)
    return graph, case


def _questions(graph, case, dx: str) -> list[dict]:
    ledger = {"rows": {dx: {"status": "open"}}}
    sections = render_code_sections(case=case, ledger=ledger, graph=graph)
    return [q for q in sections["questions_for_doctor"]["items"] if dx in _dxs(q)]


def test_both_troponin_fields_high_when_only_unmet_requirements_of_stemi(tmp_path: Path) -> None:
    graph, _rows, case = _case(tmp_path, dict(CTX_VALUES))
    items = _questions(graph, case, "stemi")
    assert {q["field"] for q in items} == {slice_.ABOVE, slice_.RISE}
    assert all(q["relevance"] == "high" for q in items)


def test_unmet_ecg_side_requirement_gets_normal_relevance(tmp_path: Path) -> None:
    values = dict(CTX_VALUES)
    graph, case = _variant_case(
        tmp_path, ["extra_a", "extra_b"], "(extra_a and extra_b) or st_depression_rule", values
    )
    assert candidate_math_status(case, "dx_extra") == MATH_STATUS_PENDING
    items = _questions(graph, case, "dx_extra")
    assert {q["field"] for q in items} == {"extra_a", "extra_b"}
    assert all(q["relevance"] == "normal" for q in items)


def test_four_or_more_missing_inputs_are_still_all_high(tmp_path: Path) -> None:
    leaves = [f"extra_{i}" for i in range(5)]
    graph, case = _variant_case(
        tmp_path, leaves, "(" + " and ".join(leaves) + ") and two_contiguous_st_elevations", dict(CTX_VALUES)
    )
    assert candidate_math_status(case, "dx_extra") == MATH_STATUS_PENDING
    items = _questions(graph, case, "dx_extra")
    assert {q["field"] for q in items} == set(leaves)
    assert all(q["relevance"] == "high" for q in items)
