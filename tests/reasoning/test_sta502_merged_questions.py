"""STA-502: one doctor question per missing input, no post-mortem criteria. Real engine, no model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import pytest

from app.rerun_answers import apply_answers
from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from reasoning.report_render import render_code_sections
from tests.fixtures.sta495 import troponin_slice as slice_

SYMPTOMS_ONLY = {slice_.SYMPTOMS: True}


def _leaf(g: nx.DiGraph, name: str, label: str, description: str = "") -> None:
    g.add_node(name, type="Patient", datatype="bool", subject_key=name, label=name, Name=label, description=description)


def _case_b_like(tmp_path: Path, extra=None):
    """STEMI shares both troponin leaves with Type 1 MI; Type 1 MI also lists an autopsy exception leaf; an extra
    diagnosis shares ABOVE but still waits on an ECG-side rule (normal on its own)."""
    g = slice_.build_graph()
    _leaf(g, "type1_autopsy_exception", "Type 1 Autopsy Exception", "Autopsy shows an atherothrombotic lesion.")
    g.add_node("rule_type_1_mi", type="Rule", label="rule_type_1_mi",
               formula=f"(({slice_.ABOVE} and {slice_.RISE}) and mi_evidence_feature and two_contiguous_st_elevations)"
                       " or type1_autopsy_exception")
    for src in (slice_.ABOVE, slice_.RISE, "mi_evidence_feature", "two_contiguous_st_elevations",
                "type1_autopsy_exception"):
        g.add_edge(src, "rule_type_1_mi", relationship="triggers", relation="triggers")
    g.add_node("type_1_myocardial_infarction", type="Diagnosis", label="Type 1 Myocardial Infarction")
    g.add_edge("rule_type_1_mi", "type_1_myocardial_infarction", relationship="results_in", relation="results_in")
    # Autopsy is the only missing input of this diagnosis: nothing can be asked.
    _leaf(g, "type3_autopsy_no_mi", "Autopsy Does Not Detect MI")
    g.add_node("rule_type_3", type="Rule", formula="type3_autopsy_no_mi and mi_evidence_feature and two_contiguous_st_elevations",
               label="rule_type_3")
    for src in ("type3_autopsy_no_mi", "mi_evidence_feature", "two_contiguous_st_elevations"):
        g.add_edge(src, "rule_type_3", relationship="triggers", relation="triggers")
    g.add_node("type_3_myocardial_infarction", type="Diagnosis", label="Type 3 Myocardial Infarction")
    g.add_edge("rule_type_3", "type_3_myocardial_infarction", relationship="results_in", relation="results_in")
    # Normal on its own (ST depression is unmet) but shares ABOVE.
    g.add_node("st_depression_rule", type="Rule", formula="st_elevation_feature < 0", label="ST depression")
    g.add_edge("st_elevation_feature", "st_depression_rule", relationship="triggers", relation="triggers")
    g.add_node("rule_nstemi", type="Rule", formula=f"{slice_.ABOVE} or st_depression_rule", label="rule_nstemi")
    g.add_edge(slice_.ABOVE, "rule_nstemi", relationship="triggers", relation="triggers")
    g.add_edge("st_depression_rule", "rule_nstemi", relationship="triggers", relation="triggers")
    g.add_node("nstemi", type="Diagnosis", label="NSTEMI")
    g.add_edge("rule_nstemi", "nstemi", relationship="results_in", relation="results_in")
    if extra is not None:
        extra(g)
    path = tmp_path / "caseb.graphml"
    nx.write_graphml(g, path)
    values = dict(SYMPTOMS_ONLY)
    rows = slice_.evaluate(path, values)
    graph = nx.read_graphml(path)
    beats = [{"ordinal": i} for i in range(slice_.BEATS)]
    labels = {"patient_values": values}
    case = build_case_store(graph, visualization=rows, beats=beats, labels=labels)
    case = attach_case_reads(case, graph, visualization=rows, beats=beats, labels=labels)
    return path, graph, case


def _items(graph, case, extra_dxs: tuple[str, ...] = ()) -> list[dict]:
    dxs = extra_dxs + ("stemi", "acute_myocardial_infarction", "type_1_myocardial_infarction",
           "type_3_myocardial_infarction", "nstemi")
    ledger = {"rows": {dx: {"status": "open"} for dx in dxs}}
    sections = render_code_sections(case=case, ledger=ledger, graph=graph)
    return sections["questions_for_doctor"]["items"]


def test_troponin_is_asked_once_with_every_diagnosis_it_unlocks(tmp_path: Path) -> None:
    _path, graph, case = _case_b_like(tmp_path)
    items = _items(graph, case)
    fields = [q["field"] for q in items]
    assert len(fields) == len(set(fields))  # one question per missing input
    above = next(q for q in items if q["field"] == slice_.ABOVE)
    assert {d["diagnosis"] for d in above["diagnoses"]} >= {"stemi", "type_1_myocardial_infarction", "nstemi"}
    assert len(above["diagnoses"]) == len({d["diagnosis"] for d in above["diagnoses"]})
    rise = next(q for q in items if q["field"] == slice_.RISE)
    assert "nstemi" not in {d["diagnosis"] for d in rise["diagnoses"]}
    body = render_code_sections(
        case=case, ledger={"rows": {"stemi": {"status": "open"}}}, graph=graph
    )["questions_for_doctor"]["body"]
    assert body.count("troponin above 99th percentile url") == 1
    assert "STEMI" in body and "would unlock" in body


def test_merged_question_is_high_if_any_unlocked_diagnosis_is_high(tmp_path: Path) -> None:
    _path, graph, case = _case_b_like(tmp_path)
    above = next(q for q in _items(graph, case) if q["field"] == slice_.ABOVE)
    per_dx = {d["diagnosis"]: d["relevance"] for d in above["diagnoses"]}
    assert per_dx["stemi"] == "high"
    assert per_dx["nstemi"] == "normal"  # unchanged per-diagnosis rule
    assert above["relevance"] == "high"  # any high -> high


def test_no_postmortem_or_autopsy_question_is_ever_asked(tmp_path: Path) -> None:
    _path, graph, case = _case_b_like(tmp_path)
    items = _items(graph, case)
    fields = {q["field"] for q in items}
    assert "type1_autopsy_exception" not in fields
    assert "type3_autopsy_no_mi" not in fields
    assert not any("autopsy" in (q["field"] + q["question"]).lower() for q in items)
    # Type 3 only waits on autopsy: it unlocks nothing askable.
    assert all("type_3_myocardial_infarction" not in {d["diagnosis"] for d in q["diagnoses"]} for q in items)


def test_living_patient_leaf_with_autopsy_only_in_description_is_asked(tmp_path: Path) -> None:
    def extra(g: nx.DiGraph) -> None:
        _leaf(g, "coronary_thrombus_identified", "Coronary Thrombus Identified",
              "Thrombus seen on angiography, intracoronary imaging, or autopsy.")
        _leaf(g, "stent_thrombosis_documented", "Stent Thrombosis Documented",
              "Stent thrombosis documented by angiography or autopsy.")
        g.add_node("rule_thrombus", type="Rule", label="rule_thrombus",
                   formula="coronary_thrombus_identified and stent_thrombosis_documented and two_contiguous_st_elevations")
        for src in ("coronary_thrombus_identified", "stent_thrombosis_documented", "two_contiguous_st_elevations"):
            g.add_edge(src, "rule_thrombus", relationship="triggers", relation="triggers")
        g.add_node("thrombotic_event", type="Diagnosis", label="Thrombotic Event")
        g.add_edge("rule_thrombus", "thrombotic_event", relationship="results_in", relation="results_in")

    _path, graph, case = _case_b_like(tmp_path, extra)
    items = _items(graph, case, extra_dxs=("thrombotic_event",))
    asked = {q["field"]: q for q in items}
    for field in ("coronary_thrombus_identified", "stent_thrombosis_documented"):
        assert field in asked
        assert "thrombotic_event" in {d["diagnosis"] for d in asked[field]["diagnoses"]}


def test_answers_json_for_the_merged_question_still_reruns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ecgpipeline import cli_eval

    path, graph, case = _case_b_like(tmp_path)
    merged = [q["field"] for q in _items(graph, case) if q["field"] in (slice_.ABOVE, slice_.RISE)]
    assert sorted(merged) == sorted([slice_.ABOVE, slice_.RISE])
    answers_file = tmp_path / "answers.json"
    answers_file.write_text(json.dumps({"values": {f: True for f in merged}}), encoding="utf-8")

    started: list[dict] = []
    monkeypatch.setattr(cli_eval, "_show_es2", lambda folder: {"setup": {"setup_id": "s", "kb": str(path)}})
    monkeypatch.setattr("app.evaluation_job.start_job", lambda *a, **k: started.append(k) or {"folder": "f"})
    monkeypatch.setattr(cli_eval, "_print", lambda *a, **k: None)
    monkeypatch.setattr("app.graph_service.validate_graph_path", lambda kb, root: Path(kb))
    monkeypatch.setattr("ecgpipeline.cli_app._roots", lambda: (tmp_path, tmp_path, tmp_path))
    args = argparse.Namespace(folder="x", test="077c-t243", cost_limit=None, json=False,
                              answers=str(answers_file), override_mapped=False)
    cli_eval.cmd_evaluate_rerun(args)  # real leaf catalogue of the graph validates the merged keys
    (kw,) = started
    assert kw["answers"]["values"] == {slice_.ABOVE: True, slice_.RISE: True}

    values, stamp = apply_answers(dict(SYMPTOMS_ONLY), kw["answers"]["values"])
    assert set(stamp["answers_applied"]) == {slice_.ABOVE, slice_.RISE}
    rows = slice_.evaluate(path, values)
    assert any(r["rule_name"] == "rule_stemi" and r.get("satisfied") for r in rows)
