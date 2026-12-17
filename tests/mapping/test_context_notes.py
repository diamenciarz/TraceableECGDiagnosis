"""STA-369 notes: lossless merge, gate backstop, and a replay through run_mapping_agent."""

from __future__ import annotations

import json
from typing import Any

from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from evaluation.setup import reasoning_dependencies, rules_dependencies, stage_key
from mapping.merge import merge_worker_results, note_id_for
from mapping.orchestrate import run_mapping_agent
from mapping.projection import build_mapping_artifact
from mapping.types import DocumentResult, STATUS_READ

SUSPECTED = "Suspected stent thrombosis."
TROPONIN = "Troponin 131 ng/L at 12:50 before the procedure."
PLAN = "Repeat troponin and ECG after the procedure."
TEXT = f"{SUSPECTED} {TROPONIN} {PLAN}"


def _doc() -> dict[str, Any]:
    return {"name": "note", "link": "note", "text": TEXT}


def _span(quote: str) -> dict[str, int | str]:
    start = TEXT.index(quote)
    return {"doc_id": "note", "start": start, "end": start + len(quote)}


def _node(name: str, *, procedure: bool = True) -> dict[str, Any]:
    row = {
        "node_name": name,
        "subject_key": name,
        "label": name,
        "datatype": "bool",
        "description": "post-procedure finding",
    }
    if procedure:
        row["depends_on_procedure"] = True
    return row


def _result(document: dict[str, Any], **kwargs: Any) -> DocumentResult:
    return DocumentResult(
        document_id=document["link"],
        document_name=document["name"],
        status=STATUS_READ,
        **kwargs,
    )


def test_same_spans_different_text_both_survive_and_ids_stay_stable() -> None:
    doc = _doc()
    span = [_span(SUSPECTED)]
    first = {
        "text": "suspected thrombosis, not confirmed",
        "quotes": [SUSPECTED],
        "spans": span,
        "document_id": "note",
        "why_relevant": "suggests type 4b",
    }
    second = {
        "text": "a different reading of the same span",
        "quotes": [SUSPECTED],
        "spans": span,
        "document_id": "note",
    }
    merged = merge_worker_results(
        [_result(doc, notes=[first, second, dict(first)])],
        [_node("type4b_stent_thrombosis_evidence")],
        documents=[doc],
    )
    assert len(merged.notes) == 2
    ids = [row["note_id"] for row in merged.notes]
    assert ids[0] != ids[1]
    assert all(row["document_id"] == "note" for row in merged.notes)
    assert merged.notes[0]["why_relevant"] == "suggests type 4b"
    assert "why_relevant" not in merged.notes[1]
    assert merged.notes[0]["text"] == first["text"]
    again = merge_worker_results(
        [_result(doc, notes=list(merged.notes))],
        [_node("type4b_stent_thrombosis_evidence")],
        documents=[doc],
    )
    assert [row["note_id"] for row in again.notes] == ids
    assert note_id_for(merged.notes[0]) == ids[0]


def test_gate_backstop_keeps_the_quote_and_proposed_value() -> None:
    doc = _doc()
    node = "type4b_stent_thrombosis_evidence"
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    {
                        "subject_key": node,
                        "node_name": node,
                        "value": True,
                        "polarity": "asserted",
                        "quotes": [SUSPECTED],
                        "spans": [_span(SUSPECTED)],
                    }
                ],
            )
        ],
        [_node(node)],
        documents=[doc],
    )
    assignment = next(row for row in merged.assignments if row["subject_key"] == node)
    assert assignment.get("value") is None
    notes = [row for row in merged.notes if node in (row.get("subject_keys") or [])]
    assert notes
    assert notes[0]["origin"] == "gate_backstop"
    assert SUSPECTED in notes[0]["quotes"]
    assert notes[0]["proposed_value"] is True
    assert notes[0]["document_id"] == "note"


def test_replay_through_run_mapping_agent_files_the_three_patient_e_notes(tmp_path) -> None:
    doc = _doc()
    nodes = [
        _node("type4b_stent_thrombosis_evidence"),
        _node("procedural_troponin_above_url"),
        _node("type4a_postprocedure_troponin_gt_5_url"),
    ]
    model = ScriptedChatModel(responses=[
        ai_tool_call("read_document", {"doc": "note", "page": 1}, call_id="p"),
        ai_tool_call(
            "submit_value",
            {"node": "type4b_stent_thrombosis_evidence", "value": True, "polarity": "asserted", "quotes": [SUSPECTED]},
            call_id="v1",
        ),
        ai_tool_call(
            "submit_context_note",
            {
                "text": "Suspected stent thrombosis is not angiographic confirmation.",
                "quotes": [SUSPECTED],
                "nodes": ["type4b_stent_thrombosis_evidence"],
                "proposed_value": True,
            },
            call_id="n1",
        ),
        ai_tool_call(
            "submit_value",
            {
                "node": "procedural_troponin_above_url",
                "value": True,
                "polarity": "asserted",
                "quotes": [TROPONIN],
            },
            call_id="v2",
        ),
        ai_tool_call(
            "submit_context_note",
            {
                "text": "Pre-procedure troponin 131 ng/L at 12:50 is not a post-procedure value.",
                "quotes": [TROPONIN],
                "nodes": [
                    "procedural_troponin_above_url",
                    "type4a_postprocedure_troponin_gt_5_url",
                ],
            },
            call_id="n2",
        ),
        ai_tool_call(
            "submit_context_note",
            {
                "text": "Plan: repeat troponin and ECG after the procedure.",
                "quotes": [PLAN],
                "nodes": ["procedural_troponin_above_url"],
            },
            call_id="n3",
        ),
        ai_stop("done"),
    ])

    def factory(_spec: dict[str, Any]) -> Any:
        return model

    artifact = run_mapping_agent(
        [doc],
        nodes,
        llm_factory=factory,
        page_chars=4000,
        model="scripted",
        prompt_version="V2",
        run_root=tmp_path / "runs",
        publish_review_to_app=False,
    )
    assert artifact["schema_version"] == "map-artifact-2"
    notes = artifact["notes"]
    blob = " ".join(note["text"] + " " + " ".join(note.get("quotes") or []) for note in notes)
    assert SUSPECTED in blob
    assert "131 ng/L" in blob
    assert PLAN in blob
    thrombosis = next(
        note for note in notes
        if "type4b_stent_thrombosis_evidence" in (note.get("subject_keys") or [])
    )
    assert SUSPECTED in thrombosis["quotes"]
    assignment = next(
        row for row in artifact["assignments"]
        if row.get("subject_key") == "type4b_stent_thrombosis_evidence"
    )
    assert assignment.get("value") is None
    troponin = next(note for note in notes if "131 ng/L" in " ".join(note.get("quotes") or []))
    assert "procedural_troponin_above_url" in troponin["subject_keys"]
    assert "type4a_postprocedure_troponin_gt_5_url" in troponin["subject_keys"]
    assert any(PLAN in " ".join(note.get("quotes") or []) for note in notes)
    assert "notes" not in artifact["rules_projection"]["values"]


def test_rules_snapshot_ignores_notes_and_reasoning_key_does_not() -> None:
    doc = _doc()
    node = _node("age", procedure=False)
    node["datatype"] = "number"
    base = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    {
                        "subject_key": "age",
                        "node_name": "age",
                        "value": 70,
                        "polarity": "asserted",
                        "quotes": ["Age is 70."],
                        "spans": [{"doc_id": "note", "start": 0, "end": 4}],
                    }
                ],
            )
        ],
        [node],
        documents=[doc],
    )
    with_note = merge_worker_results(
        [
            _result(
                doc,
                candidates=base.worker_results[0].candidates,
                notes=[
                    {
                        "text": "extra context that rules must ignore",
                        "quotes": [SUSPECTED],
                        "spans": [_span(SUSPECTED)],
                        "document_id": "note",
                        "subject_keys": [],
                        "origin": "agent",
                    }
                ],
            )
        ],
        [node],
        documents=[doc],
    )
    common = dict(
        documents=[doc],
        nodes=[node],
        version="V2",
        model="scripted",
        config_digest="cfg",
        node_projection_digest="nodes",
        context_fingerprint="ctx",
        workers_complete=True,
        lead_invoked=False,
    )
    plain = build_mapping_artifact(base, **common)
    noted = build_mapping_artifact(with_note, **common)
    assert plain["rules_projection_digest"] == noted["rules_projection_digest"]
    assert plain["context_digest"] != noted["context_digest"]
    assert "extra context" not in json.dumps(plain["rules_projection"])
    rules_key = stage_key(rules_dependencies(
        delineation_output_digest="d",
        mapping_projection_digest=plain["rules_projection_digest"],
        kb_hash="kb",
        scripts_hash="s",
    ))
    same = stage_key(rules_dependencies(
        delineation_output_digest="d",
        mapping_projection_digest=noted["rules_projection_digest"],
        kb_hash="kb",
        scripts_hash="s",
    ))
    assert rules_key == same
    reason_a = stage_key(reasoning_dependencies(
        rules_output_digest="r",
        delineation_output_digest="d",
        mapping_context_digest=plain["context_digest"],
        kb_hash="kb",
        version="V9",
        model="m",
        config_digest="c",
        preclose={"enabled": False},
        document_bundle_digest=plain["context_digest"],
        labels_digest="lb1:test",
    ))
    reason_b = stage_key(reasoning_dependencies(
        rules_output_digest="r",
        delineation_output_digest="d",
        mapping_context_digest=noted["context_digest"],
        kb_hash="kb",
        version="V9",
        model="m",
        config_digest="c",
        preclose={"enabled": False},
        document_bundle_digest=noted["context_digest"],
        labels_digest="lb1:test",
    ))
    assert reason_a != reason_b
