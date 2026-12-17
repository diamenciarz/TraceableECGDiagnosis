"""STA-325 A5: clinician mapping review, picks, staleness, gate, deletion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.case_session import (
    REASONING_MAPPING_GATE,
    CaseSession,
    clear_case_sessions,
    start_case_session,
)
from app.patient_assignment import apply_patient_value_overrides
from mapping.cache import document_sha256
from mapping.delete import delete_document_extractions, delete_patient_extractions
from mapping.merge import MergeResult, candidate_set_hash, merge_worker_results, note_hash
from mapping.review import (
    NEEDS_RERUN_MESSAGE,
    accept_review,
    mapping_stage_from_disk,
    missing_payload,
    publish_review,
    review_payload,
    rules_values_from_picks,
    save_draft,
    unresolved_conflicts_from_picks,
    unresolved_conflicts_from_review,
)
from mapping.types import DocumentResult, STATUS_READ

QUOTE_TRUE = "STA325_TOKEN_TRUE"
QUOTE_FALSE = "STA325_TOKEN_FALSE"
NOTE_TEXT = "STA325_NOTE_TOKEN"
NOTE_QUOTE = "STA325_FAMILY_TOKEN"


@pytest.fixture(autouse=True)
def _clear_sessions() -> None:
    clear_case_sessions()
    yield
    clear_case_sessions()


def _bool_node(**overrides: Any) -> dict[str, Any]:
    row = {
        "node_name": "has_diabetes",
        "label": "Diabetes",
        "datatype": "bool",
        "subject_key": "has_diabetes",
        "description": "",
        "unit": "",
    }
    row.update(overrides)
    return row


def _number_node() -> dict[str, Any]:
    return {
        "node_name": "age_years",
        "label": "Age",
        "datatype": "number",
        "subject_key": "age_years",
        "description": "",
        "unit": "years",
    }


def _enum_node() -> dict[str, Any]:
    return {
        "node_name": "sex",
        "label": "Sex",
        "datatype": "enum",
        "subject_key": "sex",
        "allowed_values": ["female", "male"],
        "description": "",
        "unit": "",
    }


def _doc(name: str, text: str) -> dict[str, Any]:
    return {"name": name, "link": name, "text": text}


def _span(doc_id: str, text: str, quote: str) -> dict[str, Any]:
    start = text.index(quote)
    return {"doc_id": doc_id, "start": start, "end": start + len(quote)}


def _candidate(*, subject_key: str, value: Any, polarity: str, document: dict[str, Any], quote: str) -> dict[str, Any]:
    return {
        "subject_key": subject_key,
        "node_name": subject_key,
        "label": subject_key,
        "value": value,
        "polarity": polarity,
        "quotes": [quote],
        "spans": [_span(document["link"], document["text"], quote)],
    }


def _result(document: dict[str, Any], *, candidates: list[dict[str, Any]] | None = None, notes: list[dict[str, Any]] | None = None) -> DocumentResult:
    return DocumentResult(
        document_id=document["link"],
        document_name=document["name"],
        status=STATUS_READ,
        candidates=list(candidates or []),
        notes=list(notes or []),
        patient_id="p-review",
    )


def _conflict_docs() -> tuple[dict[str, Any], dict[str, Any]]:
    return _doc("clinic", QUOTE_TRUE), _doc("intake", QUOTE_FALSE)


def _merged_conflict(*, status: str = "escalated", chosen: Any = True, with_note: bool = False) -> tuple[MergeResult, list[dict[str, Any]], list[dict[str, Any]]]:
    doc_a, doc_b = _conflict_docs()
    notes: list[dict[str, Any]] = []
    if with_note:
        doc_a = _doc("clinic", f"{QUOTE_TRUE} {NOTE_QUOTE}")
        notes = [
            {
                "text": NOTE_TEXT,
                "quotes": [NOTE_QUOTE],
                "spans": [_span("clinic", doc_a["text"], NOTE_QUOTE)],
                "why_relevant": "family history marker",
            }
        ]
    documents = [doc_a, doc_b]
    nodes = [_bool_node()]
    merged = merge_worker_results(
        [
            _result(
                doc_a,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        value=True,
                        polarity="asserted",
                        document=doc_a,
                        quote=QUOTE_TRUE,
                    )
                ],
                notes=notes,
            ),
            _result(
                doc_b,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        value=False,
                        polarity="explicitly_negative",
                        document=doc_b,
                        quote=QUOTE_FALSE,
                    )
                ],
            ),
        ],
        nodes,
        documents=documents,
    )
    digest = merged.candidate_set_hashes["has_diabetes"]
    resolution: dict[str, Any] = {
        "status": status,
        "subject_key": "has_diabetes",
        "candidate_set_hash": digest,
        "candidates": [
            {"value": True, "quotes": [QUOTE_TRUE], "comment": "clinic"},
            {"value": False, "quotes": [QUOTE_FALSE], "comment": "intake"},
        ],
        "comment": "leave" if status == "escalated" else "",
        "reason": "clinic note" if status == "conflict" else "",
    }
    if status == "conflict":
        resolution["chosen"] = chosen
    if status == "clear":
        resolution["value"] = chosen
    merged.resolutions = [resolution]
    if with_note and merged.notes:
        note = merged.notes[0]
        merged.note_verdicts = [
            {
                "note_id": note["note_id"],
                "note_hash": note["note_hash"],
                "verdict": "supported",
                "reason": "quotes support the note",
                "offered_for_review": True,
            }
        ]
    return merged, documents, nodes


def _patch_reviews(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "mapping_reviews"
    root.mkdir()
    monkeypatch.setattr("mapping.paths.REVIEWS_DIR", root)
    return root


def _meta(_session: CaseSession) -> dict[str, Any]:
    return {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]}


def _evaluate(session: CaseSession) -> dict[str, Any]:
    return {"candidates": [{"id": "acute_myocardial_infarction", "math_status": "present", "values": dict(session.patient_values)}]}


def _start(tmp_path: Path, **kwargs: Any) -> CaseSession:
    defaults = dict(
        patient_id="p-review",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        synchronous=True,
    )
    defaults.update(kwargs)
    return start_case_session(**defaults)


def test_nothing_to_review_is_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged = MergeResult(assignments=[], conflicts=[], notes=[], resolutions=[], note_verdicts=[])
    payload = publish_review("p-review", merged, [_bool_node()], [])
    assert payload["state"] == "done"
    assert payload["counts"] == {"escalated": 0, "decided": 0}
    assert mapping_stage_from_disk("p-review") is None


def test_nothing_to_review_clears_previous_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review("p-review", merged, nodes, documents)
    assert (root / "p-review" / "snapshot.json").is_file()
    empty = MergeResult(assignments=[], conflicts=[], notes=[], resolutions=[], note_verdicts=[])
    payload = publish_review("p-review", empty, nodes, documents)
    assert payload["state"] == "done"
    assert mapping_stage_from_disk("p-review") is None
    assert not (root / "p-review").exists()


def test_publish_sets_action_required_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated", with_note=True)
    payload = publish_review("p-review", merged, nodes, documents)
    assert payload["state"] == "action_required"
    assert payload["counts"] == {"escalated": 1, "decided": 0}
    assert payload["escalated"][0]["datatype"] == "bool"
    assert "notes" not in payload
    stage = mapping_stage_from_disk("p-review")
    assert stage is not None
    assert stage["state"] == "action_required"
    assert stage["detail"] == payload["counts"]


def test_decided_and_resolved_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="conflict")
    payload = publish_review("p-review", merged, nodes, documents)
    assert payload["counts"]["decided"] == 1
    assert payload["decided"][0]["agent_choice"] is True
    assert payload["can_accept"] is True
    clear_case_sessions()
    merged_clear, documents, nodes = _merged_conflict(status="clear")
    merged_clear.resolutions[0]["subject_key"] = "has_diabetes"
    payload = publish_review("p-review", merged_clear, nodes, documents)
    assert payload["resolved"][0]["resolution_status"] == "clear"


def test_enum_payload_lists_allowed_values_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    doc = _doc("clinic", "STA325_SEX_FEMALE")
    node = _enum_node()
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="sex",
                        value="female",
                        polarity="asserted",
                        document=doc,
                        quote="STA325_SEX_FEMALE",
                    ),
                    {
                        **_candidate(
                            subject_key="sex",
                            value="male",
                            polarity="asserted",
                            document=doc,
                            quote="STA325_SEX_FEMALE",
                        ),
                        "value": "male",
                    },
                ],
            )
        ],
        [node],
        documents=[doc],
    )
    merged.resolutions = [
        {
            "status": "escalated",
            "subject_key": "sex",
            "candidate_set_hash": merged.candidate_set_hashes["sex"],
            "candidates": [{"value": "female", "quotes": ["STA325_SEX_FEMALE"]}, {"value": "male", "quotes": ["STA325_SEX_FEMALE"]}],
            "comment": "unclear",
        }
    ]
    payload = publish_review("p-review", merged, [node], [doc])
    assert payload["escalated"][0]["allowed_values"] == ["female", "male"]
    assert payload["escalated"][0]["datatype"] == "enum"


def test_unknown_pick_is_omitted_from_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    doc = _conflict_docs()[0]
    nodes = [_bool_node()]
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        value=True,
                        polarity="asserted",
                        document=doc,
                        quote=QUOTE_TRUE,
                    )
                ],
            )
        ],
        nodes,
        documents=[doc],
    )
    digest = merged.candidate_set_hashes["has_diabetes"]
    merged.resolutions = [
        {
            "status": "escalated",
            "subject_key": "has_diabetes",
            "candidate_set_hash": digest,
            "candidates": [{"value": True, "quotes": [QUOTE_TRUE]}],
            "comment": "single source",
        }
    ]
    publish_review("p-review", merged, nodes, [doc])
    accepted = accept_review(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "value": None,
                "unknown": True,
                "candidate_set_hash": digest,
            }
        ],
    )
    assert accepted["accepted"] is True
    values = rules_values_from_picks(accepted["picks"])
    assert values == {}
    applied = apply_patient_value_overrides({"has_diabetes": True}, values)
    assert applied["has_diabetes"] is True
    stripped = dict(applied)
    stripped.pop("has_diabetes", None)
    assert "has_diabetes" not in apply_patient_value_overrides(stripped, values)


def test_notes_never_reach_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="conflict", with_note=True)
    payload = publish_review("p-review", merged, nodes, documents)
    note_id = merged.notes[0]["note_id"]
    accepted = accept_review(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "value": True,
                "unknown": False,
                "candidate_set_hash": merged.candidate_set_hashes["has_diabetes"],
            },
        ],
    )
    values = rules_values_from_picks(accepted["picks"], nodes=nodes)
    assert values == {"has_diabetes": True}
    assert all(row.get("kind") != "note" for row in [{"kind": "node", **values}])
    assert "note_id" not in values
    assert note_id not in values


def test_accept_leaves_agent_resolutions_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="conflict")
    publish_review("p-review", merged, nodes, documents)
    folder = tmp_path / "mapping_reviews" / "p-review"
    before = (folder / "snapshot.json").read_text(encoding="utf-8")
    original = json.loads(before)["resolutions"]
    accept_review(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "value": False,
                "candidate_set_hash": merged.candidate_set_hashes["has_diabetes"],
            }
        ],
    )
    after = json.loads((folder / "snapshot.json").read_text(encoding="utf-8"))
    assert after["resolutions"] == original
    assert json.loads(before)["resolutions"] == original


def test_draft_survives_and_rebuilds_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review("p-review", merged, nodes, documents)
    digest = merged.candidate_set_hashes["has_diabetes"]
    save_draft(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "value": True,
                "candidate_set_hash": digest,
            }
        ],
    )
    payload = review_payload("p-review")
    assert payload["draft"][0]["value"] is True
    stage = mapping_stage_from_disk("p-review")
    assert stage is not None
    assert stage["state"] == "action_required"


def test_stale_hash_returns_to_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="conflict")
    publish_review("p-review", merged, nodes, documents)
    digest = merged.candidate_set_hashes["has_diabetes"]
    accept_review(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "value": True,
                "candidate_set_hash": digest,
            }
        ],
    )
    assert mapping_stage_from_disk("p-review")["state"] == "done"
    stale_docs = [_doc("clinic", f"{QUOTE_TRUE} extra"), documents[1]]
    stale_merged = merge_worker_results(
        [
            _result(
                stale_docs[0],
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        value=True,
                        polarity="asserted",
                        document=stale_docs[0],
                        quote=QUOTE_TRUE,
                    )
                ],
            ),
            _result(
                stale_docs[1],
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        value=False,
                        polarity="explicitly_negative",
                        document=stale_docs[1],
                        quote=QUOTE_FALSE,
                    )
                ],
            ),
        ],
        nodes,
        documents=stale_docs,
    )
    stale_merged.resolutions = [
        {
            "status": "conflict",
            "subject_key": "has_diabetes",
            "candidate_set_hash": stale_merged.candidate_set_hashes["has_diabetes"],
            "chosen": False,
            "candidates": merged.resolutions[0]["candidates"],
            "reason": "new resolution",
        }
    ]
    payload = publish_review("p-review", stale_merged, nodes, stale_docs)
    assert payload["state"] == "action_required"
    assert payload["stale"] is True
    assert payload["picks"][0]["stale"] is True
    assert payload["picks"][0]["value"] is True
    assert payload["decided"][0]["agent_choice"] is False
    assert mapping_stage_from_disk("p-review")["state"] == "action_required"


def test_same_candidates_keep_picks_across_prompt_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="conflict")
    publish_review("p-review", merged, nodes, documents)
    digest = merged.candidate_set_hashes["has_diabetes"]
    accept_review(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "value": True,
                "candidate_set_hash": digest,
            }
        ],
    )
    tagged = DocumentResult(
        document_id=documents[0]["link"],
        document_name=documents[0]["name"],
        status=STATUS_READ,
        candidates=[
            {
                **_candidate(
                    subject_key="has_diabetes",
                    value=True,
                    polarity="asserted",
                    document=documents[0],
                    quote=QUOTE_TRUE,
                ),
                "prompt_version": "V9",
                "model": "other-model",
            }
        ],
        patient_id="p-review",
    )
    other = merge_worker_results(
        [
            tagged,
            _result(
                documents[1],
                candidates=[
                    _candidate(
                        subject_key="has_diabetes",
                        value=False,
                        polarity="explicitly_negative",
                        document=documents[1],
                        quote=QUOTE_FALSE,
                    )
                ],
            ),
        ],
        nodes,
        documents=documents,
    )
    assert other.candidate_set_hashes["has_diabetes"] == digest
    other.resolutions = list(merged.resolutions)
    payload = publish_review("p-review", other, nodes, documents)
    assert payload["accepted"] is True
    assert payload["state"] == "done"
    assert payload["stale"] is False
    assert payload["picks"][0]["value"] is True


def test_missing_session_payload_asks_to_rerun() -> None:
    payload = missing_payload()
    assert payload["needs_rerun"] is True
    assert payload["message"] == NEEDS_RERUN_MESSAGE
    assert payload["can_accept"] is False


def test_case_session_action_required_holds_math_and_409s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review("p-review", merged, nodes, documents)
    clear_case_sessions()

    def delineate_fn(_session: CaseSession):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(tmp_path, delineate_fn=delineate_fn)
    assert session.stages["mapping"]["state"] == "action_required"
    assert session.stages["mapping"]["detail"]["escalated"] == 1
    assert session.stages["math"]["state"] == "queued"
    with pytest.raises(HTTPException) as err:
        session.request_run()
    assert err.value.status_code == 409
    assert err.value.detail == REASONING_MAPPING_GATE
    client = TestClient(__import__("app.main", fromlist=["app"]).app)
    refused = client.post(f"/api/case-sessions/{session.id}/run")
    assert refused.status_code == 409
    assert refused.json()["detail"] == REASONING_MAPPING_GATE
    review = client.get(f"/api/case-sessions/{session.id}/mapping-review")
    assert review.status_code == 200
    assert review.json()["escalated"]
    digest = merged.candidate_set_hashes["has_diabetes"]
    accepted = client.post(
        f"/api/case-sessions/{session.id}/mapping-review/accept",
        json={
            "picks": [
                {
                    "kind": "node",
                    "node_name": "has_diabetes",
                    "value": False,
                    "unknown": False,
                    "candidate_set_hash": digest,
                }
            ]
        },
    )
    assert accepted.status_code == 200
    body = accepted.json()
    assert body["stages"]["mapping"]["state"] == "done"
    assert body["stages"]["math"]["state"] == "done"
    assert session.patient_values.get("has_diabetes") is False
    assert "STA325" not in json.dumps(session.events_log)


def test_draft_rebuilds_after_session_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review("p-review", merged, nodes, documents)
    digest = merged.candidate_set_hashes["has_diabetes"]
    save_draft(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "value": False,
                "candidate_set_hash": digest,
            }
        ],
    )
    clear_case_sessions()

    def delineate_fn(_session: CaseSession):
        yield {"start_sample": 0, "end_sample": 200}

    first = _start(tmp_path, delineate_fn=delineate_fn)
    assert first.stages["mapping"]["state"] == "action_required"
    payload = first.mapping_review_payload()
    assert payload["draft"][0]["value"] is False
    first_id = first.id
    clear_case_sessions()
    second = _start(tmp_path, delineate_fn=delineate_fn)
    assert second.id != first_id
    assert second.stages["mapping"]["state"] == "action_required"
    rebuilt = second.mapping_review_payload()
    assert rebuilt["draft"][0]["value"] is False
    missing = TestClient(__import__("app.main", fromlist=["app"]).app).get(
        f"/api/case-sessions/{first_id}/mapping-review"
    )
    assert missing.status_code == 404


def test_delete_patient_and_document_removes_picks_and_drafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reviews = _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated", with_note=True)
    publish_review("p-review", merged, nodes, documents)
    digest = merged.candidate_set_hashes["has_diabetes"]
    save_draft(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "unknown": True,
                "candidate_set_hash": digest,
            }
        ],
    )
    folder = reviews / "p-review"
    assert folder.is_dir()
    delete_document_extractions("p-review", documents[0], review_root=reviews)
    assert not folder.exists()
    publish_review("p-review", merged, nodes, documents)
    assert (reviews / "p-review").is_dir()
    delete_patient_extractions("p-review", review_root=reviews)
    assert not (reviews / "p-review").exists()
    assert list(reviews.glob("**/*")) == []


def test_number_node_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    doc = _doc("clinic", "STA325_AGE_71")
    node = _number_node()
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="age_years",
                        value=71,
                        polarity="asserted",
                        document=doc,
                        quote="STA325_AGE_71",
                    ),
                    _candidate(
                        subject_key="age_years",
                        value=68,
                        polarity="asserted",
                        document=doc,
                        quote="STA325_AGE_71",
                    ),
                ],
            )
        ],
        [node],
        documents=[doc],
    )
    merged.resolutions = [
        {
            "status": "escalated",
            "subject_key": "age_years",
            "candidate_set_hash": merged.candidate_set_hashes["age_years"],
            "candidates": [{"value": 71, "quotes": ["STA325_AGE_71"]}, {"value": 68, "quotes": ["STA325_AGE_71"]}],
            "comment": "two ages",
        }
    ]
    payload = publish_review("p-review", merged, [node], [doc])
    assert payload["escalated"][0]["datatype"] == "number"
    accepted = accept_review(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "age_years",
                "value": 71,
                "candidate_set_hash": merged.candidate_set_hashes["age_years"],
            }
        ],
    )
    assert rules_values_from_picks(accepted["picks"], nodes=[node]) == {"age_years": 71}


def test_unknown_accept_blocked_for_number_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    doc = _doc("clinic", "STA348_DAYS")
    node = {
        "node_name": "days_since_prior_mi",
        "label": "Days Since Prior MI",
        "datatype": "number",
        "subject_key": "days_since_prior_mi",
        "description": "",
        "unit": "",
    }
    merged = merge_worker_results(
        [
            _result(
                doc,
                candidates=[
                    _candidate(
                        subject_key="days_since_prior_mi",
                        value=33,
                        polarity="asserted",
                        document=doc,
                        quote="STA348_DAYS",
                    ),
                    _candidate(
                        subject_key="days_since_prior_mi",
                        value=24,
                        polarity="asserted",
                        document=doc,
                        quote="STA348_DAYS",
                    ),
                ],
            )
        ],
        [node],
        documents=[doc],
    )
    digest = merged.candidate_set_hashes["days_since_prior_mi"]
    merged.resolutions = [
        {
            "status": "escalated",
            "subject_key": "days_since_prior_mi",
            "candidate_set_hash": digest,
            "candidates": [
                {"value": 33, "quotes": ["STA348_DAYS"]},
                {"value": 24, "quotes": ["STA348_DAYS"]},
            ],
            "comment": "two dates",
        }
    ]
    publish_review("p-review", merged, [node], [doc])
    unknown_pick = [
        {
            "kind": "node",
            "node_name": "days_since_prior_mi",
            "unknown": True,
            "candidate_set_hash": digest,
        }
    ]
    refused = accept_review("p-review", unknown_pick)
    assert refused["accepted"] is False
    assert refused["error"] == "days_since_prior_mi"
    assert rules_values_from_picks(refused["picks"]) == {}
    snapshot = json.loads(
        (tmp_path / "mapping_reviews" / "p-review" / "snapshot.json").read_text(encoding="utf-8")
    )
    conflicts = unresolved_conflicts_from_picks(snapshot, unknown_pick)
    assert conflicts == [
        {
            "node_name": "days_since_prior_mi",
            "label": "Days Since Prior MI",
            "values": [33, 24],
            "unit": "days",
        }
    ]
    assert unresolved_conflicts_from_review("p-review") == conflicts

    chosen = accept_review(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "days_since_prior_mi",
                "value": 33,
                "candidate_set_hash": digest,
            }
        ],
    )
    assert rules_values_from_picks(chosen["picks"], nodes=[node]) == {"days_since_prior_mi": 33}
    assert unresolved_conflicts_from_picks(snapshot, chosen["picks"]) == []
    assert unresolved_conflicts_from_review("p-review") == []


def test_candidate_set_hash_helper_still_ignores_prompt() -> None:
    doc = _doc("clinic", QUOTE_TRUE)
    hashes = {"clinic": document_sha256(doc["text"])}
    rows = [
        _candidate(
            subject_key="has_diabetes",
            value=True,
            polarity="asserted",
            document=doc,
            quote=QUOTE_TRUE,
        )
    ]
    tagged = [{**rows[0], "prompt_version": "other", "model": "x"}]
    assert candidate_set_hash("has_diabetes", rows, hashes) == candidate_set_hash("has_diabetes", tagged, hashes)
    assert note_hash({"text": NOTE_TEXT, "quotes": [NOTE_QUOTE], "spans": []}, hashes).startswith("nth1:")
