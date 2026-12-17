"""Mapping review: note-backed fields first, accept without acting on them."""

from __future__ import annotations

from pathlib import Path

from mapping.merge import MergeResult, merge_worker_results
from mapping.review import (
    accept_review,
    deferred_from_picks,
    labs_from_picks,
    publish_review,
    rules_values_from_picks,
)
from mapping.types import DocumentResult, STATUS_READ

QUOTE = "Suspected stent thrombosis."
TEXT = f"Clinic. {QUOTE} Age is 70."


def _doc() -> dict:
    return {"name": "clinic", "link": "clinic", "text": TEXT}


def _span() -> dict:
    start = TEXT.index(QUOTE)
    return {"doc_id": "clinic", "start": start, "end": start + len(QUOTE)}


def _node(name: str, **extra) -> dict:
    row = {
        "node_name": name,
        "subject_key": name,
        "label": name,
        "datatype": "bool",
        "description": "",
    }
    row.update(extra)
    return row


def _merged() -> MergeResult:
    doc = _doc()
    backed = "type4b_stent_thrombosis_evidence"
    other = "procedural_troponin_above_url"
    return merge_worker_results(
        [
            DocumentResult(
                document_id="clinic",
                document_name="clinic",
                status=STATUS_READ,
                notes=[
                    {
                        "text": "suspected, not confirmed",
                        "quotes": [QUOTE],
                        "spans": [_span()],
                        "document_id": "clinic",
                        "subject_keys": [backed],
                        "proposed_value": True,
                        "origin": "agent",
                    }
                ],
            )
        ],
        [
            _node(backed, depends_on_procedure=True, description="post-procedure"),
            _node(other, depends_on_procedure=True, description="post-procedure"),
        ],
        documents=[doc],
    )


def test_note_backed_fields_come_first_and_the_rest_are_counted(tmp_path: Path) -> None:
    from mapping.review import build_missing_context

    merged = _merged()
    nodes = [
        _node("type4b_stent_thrombosis_evidence"),
        _node("procedural_troponin_above_url"),
    ]
    # Notes do not open a review. The ordering still holds on the snapshot helper.
    payload = publish_review("p1", merged, nodes, [_doc()], root=tmp_path)
    assert payload["state"] == "done"
    assert not (tmp_path / "p1").exists()
    missing = build_missing_context(merged, nodes)
    assert missing["note_backed"]
    assert missing["note_backed"][0]["subject_key"] == "type4b_stent_thrombosis_evidence"
    assert QUOTE in missing["note_backed"][0]["notes"][0]["quotes"]
    collapsed = missing["collapsed"]
    assert collapsed["count"] == len(collapsed["items"])


def test_accept_needs_no_action_on_missing_context(tmp_path: Path) -> None:
    merged = _merged()
    merged.resolutions = [
        {
            "subject_key": "has_diabetes",
            "status": "conflict",
            "value": True,
            "candidate_set_hash": "csh-missing",
            "candidates": [{"value": True}],
        }
    ]
    nodes = [
        _node("type4b_stent_thrombosis_evidence"),
        _node("procedural_troponin_above_url"),
        _node("has_diabetes"),
    ]
    publish_review("p1", merged, nodes, [_doc()], root=tmp_path)
    accepted = accept_review(
        "p1",
        [{
            "kind": "node",
            "node_name": "has_diabetes",
            "value": True,
            "unknown": False,
            "candidate_set_hash": "csh-missing",
        }],
        root=tmp_path,
    )
    assert accepted.get("error") in {None, ""}
    assert accepted["accepted"] is True
    assert accepted["missing_context"]["note_backed"]


def test_cli_and_http_drafts_do_not_run(tmp_path: Path) -> None:
    import argparse

    from fastapi.testclient import TestClient

    from app.case_session import CaseSession, _SESSIONS
    from app.main import app
    from ecgpipeline.cli_app import cmd_case_set_lab, cmd_case_set_value

    session = CaseSession(
        "p1",
        "uploaded:demo/rec",
        "demo.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
    )
    session.mapping_artifact = {
        "assignments": [
            {"node_name": "age", "subject_key": "age", "datatype": "number"},
            {
                "node_name": "sex",
                "subject_key": "sex",
                "datatype": "enum",
                "allowed_values": ["F", "M"],
            },
        ]
    }
    _SESSIONS[session.id] = session
    try:
        assert cmd_case_set_value(argparse.Namespace(session=session.id, node="age", value="71", json=True)) == 0
        assert cmd_case_set_lab(argparse.Namespace(
            session=session.id,
            metric="troponin",
            value="80",
            unit="ng/L",
            url="14",
            assay="roche-elecsys",
            time="13:10",
            role="post",
            hours="1",
            json=True,
        )) == 0
        client = TestClient(app)
        response = client.put(
            f"/api/case-sessions/{session.id}/patient-values/draft",
            json={"values": {"sex": "F"}},
        )
        assert response.status_code == 200
        body = response.json()
        assert "ran" not in body  # a draft save never runs the model or applies values
        rows = {row["id"]: row for row in body["fields"]}
        assert rows["sex"]["draft"] == "F" and rows["age"]["draft"] == 71
        assert body["draft_count"] == 3  # age + sex + the troponin lab
        assert [lab["metric"] for lab in body["lab_drafts"]] == ["troponin"]
        assert rows["age"]["value"] is None and rows["sex"]["value"] is None
        assert session.patient_values == {}
        assert session.value_drafts["age"] == 71
        assert session.value_drafts["sex"] == "F"
        assert session.lab_drafts[0]["metric"] == "troponin"
        assert session.lab_drafts[0]["url"] == 14
    finally:
        _SESSIONS.pop(session.id, None)


def test_enter_promote_defer_and_lab_picks() -> None:
    picks = [
        {"action": "enter", "node_name": "age", "value": 70},
        {"action": "promote", "node_name": "type4b_stent_thrombosis_evidence", "proposed_value": True},
        {"action": "defer", "node_name": "procedural_troponin_above_url"},
        {"action": "enter_lab", "metric": "troponin", "value": 80, "unit": "ng/L", "url": 14, "assay": "roche", "role": "post"},
        {"kind": "note", "note_id": "note_x", "text": "ignored"},
    ]
    values = rules_values_from_picks(
        picks,
        nodes=[
            _node("age", datatype="number"),
            _node("type4b_stent_thrombosis_evidence"),
        ],
    )
    assert values == {"age": 70, "type4b_stent_thrombosis_evidence": True}
    labs = labs_from_picks(picks)
    assert labs[0]["provenance"] == "clinician"
    assert labs[0]["value"] == 80
    assert labs[0]["url"] == 14
    deferred = deferred_from_picks(picks)
    assert deferred[0]["node_name"] == "procedural_troponin_above_url"
