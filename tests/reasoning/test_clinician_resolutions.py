"""A clinician conflict resolution reaches every agent-visible surface as settled.

No model is called: each surface here is what a stubbed lead or worker would be
handed (clinician block, delivered notes, read tools, context-tab table). The
reviewed copy is built exactly as the evaluation host builds it.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import networkx as nx

from app.evaluation_review import reviewed_copy
from app.mapping_service import assignment_rows_from_artifact
from mapping.review import reviewed_inputs
from reasoning.context_notes import scrub_note
from reasoning.context_tabs import mapping_table_block
from reasoning.mapped_context import (
    clinician_from_review,
    delivery_text,
    install_on_case,
    model_item,
    render_clinician_block,
    assign_routing,
)
from reasoning.read_tools import make_read_tools_from_case, read_context_note, read_mapping_evidence, read_patient

NODE = "days_since_prior_mi"
CONFIG = {"mapped_context_only": True}
QUOTE_24 = "Admitted 30 September 2026 with chest pain"
QUOTE_33 = "Admitted 9 October 2026 with chest pain"


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("reinfarction", type="Diagnosis", Name="Reinfarction")
    graph.add_node(NODE, type="Patient", Name="Days since prior MI", subject_key=NODE, datatype="number")
    graph.add_edge(NODE, "reinfarction")
    return graph


def _candidates() -> list[dict[str, Any]]:
    return [
        {"candidate_id": "cand:a", "value": 24, "quotes": [QUOTE_24], "spans": [], "comment": "note A"},
        {"candidate_id": "cand:b", "value": 33, "quotes": [QUOTE_33], "spans": [], "comment": "note B"},
    ]


def _note(note_id: str, text: str, subjects: list[str], proposed: Any, quotes: list[str]) -> dict[str, Any]:
    return {
        "note_id": note_id,
        "text": text,
        "quotes": quotes,
        "spans": [],
        "document_id": "doc1",
        "subject_keys": subjects,
        "proposed_value": proposed,
        "why_relevant": "date of prior MI",
        "origin": "agent",
        "verdict": "supported",
    }


def _artifact() -> dict[str, Any]:
    return {
        "signal_id": "dataset:demo/E55",
        "rules_projection": {
            "values": {"age": 70},
            "unknown": [NODE],
            "alternatives": {NODE: _candidates()},
        },
        "assignments": [
            {"subject_key": NODE, "node_name": NODE, "status": "conflict", "value": 33, "quotes": [QUOTE_24, QUOTE_33],
             "candidates": _candidates()},
            {"subject_key": "age", "node_name": "age", "status": "clear", "value": 70, "quotes": ["70 years"]},
        ],
        "conflicts": [{"subject_key": NODE, "node_name": NODE, "candidates": _candidates()}],
        "resolutions": [{"subject_key": NODE, "status": "escalated", "candidates": _candidates(), "reason": "dates differ"}],
        "notes": [
            _note("n_old", "Collateral A says MI on 30 September (24 days).", [NODE], 24, [QUOTE_24]),
            _note("n_new", "Collateral B says MI on 9 October (33 days).", [NODE], 33, [QUOTE_33]),
            _note("n_other", "Patient is a smoker.", [], None, ["smoker"]),
        ],
        "note_verdicts": [],
        "documents": [{"document_id": "doc1", "name": "doc1"}],
        "context_digest": "c1",
    }


def _snapshot() -> dict[str, Any]:
    return {
        "nodes": [
            {"node_name": NODE, "label": "Days since prior MI", "section": "escalated", "datatype": "number",
             "candidates": _candidates()},
        ]
    }


def _pick(value: Any = 24, cid: str = "cand:a") -> dict[str, Any]:
    return {"kind": "node", "node_name": NODE, "candidate_set_hash": "h", "unknown": False, "value": value,
            "candidate_id": cid, "comment": "nursing chart confirms 30 September",
            "picked_at": "2026-11-02T10:00:00Z", "blind": True}


def _reviewed(artifact: dict[str, Any] | None = None, pick: dict[str, Any] | None = None) -> dict[str, Any]:
    artifact = artifact or _artifact()
    picks = [pick or _pick()]
    inputs = reviewed_inputs(_snapshot(), picks, artifact["rules_projection"])
    return reviewed_copy(artifact, _snapshot(), picks, inputs)


def _case(bundle: dict[str, Any], value: Any = 24) -> dict[str, Any]:
    case: dict[str, Any] = {
        "signal_id": "dataset:demo/E55",
        "candidates": [{"id": "reinfarction", "missing_patient": []}],
        "evaluability": {"patient_fields": {"available": [NODE], "missing": []}},
        "reads": {"patient": {NODE: {"id": NODE, "ref": f"patient:{NODE}", "present": True, "value": value}}},
    }
    install_on_case(case, bundle, config=CONFIG, graph=_graph())
    assign_routing(case, _graph())
    return case


def _everything(case: dict[str, Any]) -> str:
    """Every agent-visible string for the case, concatenated."""
    parts = [delivery_text(case, "lead")]
    parts.append(delivery_text(case, "tree", "reinfarction"))
    parts.append(read_mapping_evidence(case))
    parts.append(read_patient(case))
    parts.append(read_patient(case, [NODE]))
    parts.append(read_context_note(case, "n_old"))
    parts.append(read_context_note(case, "n_new"))
    return "\n".join(parts)


def test_resolved_conflict_is_confirmed_and_other_value_superseded_on_every_surface() -> None:
    bundle = _reviewed()
    case = _case(bundle)

    block = case["clinician"]["text"]
    assert f"- {NODE}: 24 [CONFIRMED by clinician]" in block
    assert "superseded, ignore: 33" in block
    assert "comment: nursing chart confirms 30 September" in block
    assert "established fact" in block

    lead = delivery_text(case, "lead")
    assert "[CONFIRMED by clinician]" in lead
    old = json.loads(read_context_note(case, "n_old"))
    new = json.loads(read_context_note(case, "n_new"))
    assert old["text"].startswith(f"[confirmed by clinician ({NODE} = 24)]")
    assert old["resolution"]["status"] == "confirmed_by_clinician"
    assert new["text"].startswith(f"SUPERSEDED by clinician resolution ({NODE}): confirmed value is 24.")
    assert new["resolution"]["status"] == "superseded"
    assert "SUPERSEDED by clinician resolution" in delivery_text(case, "tree", "reinfarction")

    evidence = json.loads(read_mapping_evidence(case))
    assert evidence["conflict_resolutions"][0]["resolved_by"] == "clinician"
    assert evidence["conflict_resolutions"][0]["resolved_at"] == "2026-11-02T10:00:00Z"
    assert evidence["conflict_resolutions"][0]["comment"] == "nursing chart confirms 30 September"
    assignment = next(row for row in evidence["assignments"] if row["subject_key"] == NODE)
    assert assignment["value"] == 24 and assignment["status"] == "confirmed_by_clinician"
    assert assignment["quotes"] == [QUOTE_24]
    states = {row["value"]: row["status"] for row in assignment["candidates"]}
    assert states == {24: "confirmed_by_clinician", 33: "superseded"}
    assert any("SUPERSEDED by clinician resolution" in row["status_text"] for row in assignment["candidates"])
    for key in ("conflicts", "resolutions"):
        row = evidence[key][0]
        assert row["clinician_resolution"]["status"] == "confirmed_by_clinician"
        assert {c["value"]: c["status"] for c in row["candidates"]} == {24: "confirmed_by_clinician", 33: "superseded"}
    assert evidence["alternatives"] == []  # no live alternatives for a resolved node

    patient = json.loads(read_patient(case, [NODE]))["fields"][0]
    assert patient["value"] == 24 and patient["status"] == "confirmed by clinician"
    listing = json.loads(read_patient(case))["available"][0]
    assert listing["status"] == "confirmed by clinician"

    # Context tab: the mapping table row shows the confirmed value with its status.
    rows = assignment_rows_from_artifact([{"node_name": NODE, "subject_key": NODE}], bundle)
    table = mapping_table_block(rows)
    assert table is not None
    shown = table["rows"][0]["value"]
    assert "24" in str(shown) and "confirmed by clinician" in str(shown)
    assert table["rows"][0]["quote"] == QUOTE_24

    # Rule outputs that use the value carry the confirmed status.
    from reasoning.read_tools import _patient_input_rows

    inputs = _patient_input_rows(case, {NODE: 24})
    assert inputs[0]["status"] == "confirmed by clinician"

    # The node is no longer listed as unknown.
    assert NODE not in bundle["rules_projection"]["unknown"]
    assert bundle["rules_projection"]["values"][NODE] == 24


def test_unconfirmed_phrasing_is_not_attached_to_the_value() -> None:
    case = _case(_reviewed())
    text = _everything(case).lower()
    assert "unconfirmed" not in text and "estimated" not in text


def test_audit_data_is_preserved() -> None:
    artifact = _artifact()
    before = copy.deepcopy(artifact)
    snapshot = _snapshot()
    snapshot_before = copy.deepcopy(snapshot)
    picks = [_pick()]
    inputs = reviewed_inputs(snapshot, picks, artifact["rules_projection"])
    bundle = reviewed_copy(artifact, snapshot, picks, inputs)
    # The stored artifact, snapshot and picks are untouched.
    assert artifact == before
    assert snapshot == snapshot_before
    assert picks == [_pick()]
    # The copy keeps every candidate and quote, and the audit record lists the superseded one.
    record = bundle["conflict_resolutions"][0]
    assert record["superseded"] == [{"value": 33, "candidate_id": "cand:b", "quotes": [QUOTE_33]}]
    assert record["confirmed_value"] == 24 and record["candidate_id"] == "cand:a"
    kept = next(row for row in bundle["assignments"] if row["subject_key"] == NODE)["candidates"]
    assert [row["value"] for row in kept] == [24, 33]
    assert [n["note_id"] for n in bundle["notes"]] == ["n_old", "n_new", "n_other"]
    assert bundle["notes"][1]["text"] == artifact["notes"][1]["text"]  # raw text kept; label is added when rendered


def test_unresolved_conflict_behaves_exactly_as_before() -> None:
    artifact = _artifact()
    # No picks: nothing is annotated and the block is the legacy empty block.
    result = clinician_from_review([], [NODE], "dataset:demo/E55", annotations="", nodes=_snapshot()["nodes"])
    assert result["answers"] == []
    assert result["text"] == render_clinician_block("", []) == "Clinician annotations\n(none)\nConflict answers\n(none)"
    from reasoning.conflict_resolutions import apply_to_bundle

    body = copy.deepcopy(artifact)
    apply_to_bundle(body, [])
    assert body == artifact
    case = _case({**artifact, "clinician_block": result["text"], "conflict_answers": [], "review_digest": "r",
                  "annotations_text": ""})
    text = _everything(case)
    for marker in ("CONFIRMED", "SUPERSEDED", "confirmed by clinician", "conflict_resolutions", '"resolution"', "clinician_resolution"):
        assert marker not in text
    evidence = json.loads(read_mapping_evidence(case))
    assert evidence["alternatives"] == [NODE]  # still listed, as before
    assert NODE in artifact["rules_projection"]["unknown"]


def test_case_without_conflicts_gives_byte_identical_agent_input() -> None:
    artifact = _artifact()
    artifact["conflicts"] = []
    artifact["resolutions"] = []
    artifact["notes"] = [_note("n_other", "Patient is a smoker.", [], None, ["smoker"])]
    inputs = reviewed_inputs({"nodes": []}, [], artifact["rules_projection"])
    bundle = reviewed_copy(artifact, {"nodes": []}, [], inputs)
    assert "conflict_resolutions" not in bundle
    assert bundle["notes"] == artifact["notes"]
    assert bundle["assignments"] == artifact["assignments"]
    assert bundle["rules_projection"]["unknown"] == [NODE]
    assert bundle["rules_projection"]["alternatives"] == artifact["rules_projection"]["alternatives"]
    assert bundle["clinician_block"] == "Clinician annotations\n(none)\nConflict answers\n(none)"
    case = _case(bundle)
    note = json.loads(read_context_note(case, "n_other"))
    assert set(note) == {"id", "text", "why_relevant", "links", "unresolved"}
    assert set(model_item(artifact["notes"][0], case)) == set(note)
    assert set(scrub_note(artifact["notes"][0], case)) == {
        "note_id", "text", "quotes", "spans", "document_id", "subject_keys", "origin", "why_relevant", "verdict",
    }
    field = json.loads(read_patient(case, [NODE]))["fields"][0]
    assert set(field) == {"id", "ref", "present", "value"}
    assert "conflict_resolutions" not in json.loads(read_mapping_evidence(case))


def test_resolution_to_the_other_value_flips_the_markings() -> None:
    bundle = _reviewed(pick=_pick(33, "cand:b"))
    case = _case(bundle, value=33)
    assert f"- {NODE}: 33 [CONFIRMED by clinician]" in case["clinician"]["text"]
    assert "superseded, ignore: 24" in case["clinician"]["text"]
    assert json.loads(read_context_note(case, "n_old"))["resolution"]["status"] == "superseded"
    assert json.loads(read_context_note(case, "n_new"))["resolution"]["status"] == "confirmed_by_clinician"


def test_prepare_bundle_marks_resolution_for_the_app_store_path() -> None:
    """The clinician-store path (picks plus review rows) gets the same markings."""
    from reasoning.mapped_context import prepare_bundle

    artifact = _artifact()
    import reasoning.mapped_context as mc

    payload = {"state": "done", "escalated": _snapshot()["nodes"], "picks": [_pick()]}
    original = mc._REVIEW_PAYLOAD
    mc._REVIEW_PAYLOAD = lambda ident, scope_id="": payload
    try:
        bundle = prepare_bundle({**artifact, "patient_id": "p1"}, config=CONFIG, graph=_graph(), signal_id="uploaded:p1/rec")
    finally:
        mc._REVIEW_PAYLOAD = original
    assert bundle is not None
    assert f"- {NODE}: 24 [CONFIRMED by clinician]" in bundle["clinician_block"]
    assert next(n for n in bundle["notes"] if n["note_id"] == "n_new")["resolution"]["status"] == "superseded"
    assert NODE not in bundle["rules_projection"]["unknown"]


def test_make_read_tools_expose_the_same_status() -> None:
    case = _case(_reviewed())
    tools = {tool.name: tool for tool in make_read_tools_from_case(case)}
    out = tools["read_patient"].invoke({"fields": [NODE]})
    assert "confirmed by clinician" in out


def test_not_assessed_labels_lead_undetermined_and_keeps_not_evaluable_for_code_rows() -> None:
    from reasoning.report_render import _not_assessed_fold_body, not_assessed_reason

    evidence = {"items": {"e1": {"direction": "caveat", "claim": "collateral histories conflict", "refs": []}}}
    case: dict[str, Any] = {"evaluability": {}}
    lead_row = {"status": "undetermined", "decided_by": "agent", "evidence_ids": ["e1"], "note": ""}
    code_row = {"status": "undetermined", "decided_by": "code", "evidence_ids": [], "note": "not evaluable"}
    assert not_assessed_reason("dx", lead_row, case, evidence) == "undetermined: collateral histories conflict"
    assert _not_assessed_fold_body("dx", lead_row, case, evidence) == "undetermined: collateral histories conflict"
    assert not_assessed_reason("dx", code_row, case, evidence) == "not evaluable"
    bare = {"status": "undetermined", "decided_by": "agent", "evidence_ids": [], "note": ""}
    assert not_assessed_reason("dx", bare, case, evidence).startswith("undetermined: ")
