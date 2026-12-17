"""STA-351: mapping conflicts require a concrete pick before Accept."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mapping.merge import merge_worker_results
from mapping.review import accept_review, publish_review, save_draft

_STA325 = Path(__file__).with_name("test_sta325_review.py")
_spec = importlib.util.spec_from_file_location("test_sta325_review", _STA325)
assert _spec and _spec.loader
_sta325 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sta325)

QUOTE_TRUE = _sta325.QUOTE_TRUE
_bool_node = _sta325._bool_node
_candidate = _sta325._candidate
_conflict_docs = _sta325._conflict_docs
_merged_conflict = _sta325._merged_conflict
_patch_reviews = _sta325._patch_reviews
_result = _sta325._result
_start = _sta325._start


def test_accept_unknown_on_two_candidate_conflict_returns_subject_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review("p-review", merged, nodes, documents)
    digest = merged.candidate_set_hashes["has_diabetes"]
    payload = accept_review(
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
    assert payload["accepted"] is False
    assert payload["error"] == "has_diabetes"


def test_accept_with_pick_succeeds_for_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review("p-review", merged, nodes, documents)
    digest = merged.candidate_set_hashes["has_diabetes"]
    payload = accept_review(
        "p-review",
        [
            {
                "kind": "node",
                "node_name": "has_diabetes",
                "value": True,
                "unknown": False,
                "candidate_set_hash": digest,
            }
        ],
    )
    assert payload["accepted"] is True
    assert not payload.get("error")


def test_single_candidate_unknown_accept_still_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    payload = accept_review(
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
    assert payload["accepted"] is True


def test_draft_still_allows_unknown_on_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review("p-review", merged, nodes, documents)
    digest = merged.candidate_set_hashes["has_diabetes"]
    payload = save_draft(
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
    assert payload["can_accept"] is False
    assert payload["draft"][0]["unknown"] is True


def test_api_accept_unknown_conflict_is_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.case_session import clear_case_sessions

    _patch_reviews(monkeypatch, tmp_path)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review("p-review", merged, nodes, documents)
    clear_case_sessions()
    session = _start(tmp_path)
    digest = merged.candidate_set_hashes["has_diabetes"]
    client = TestClient(__import__("app.main", fromlist=["app"]).app)
    response = client.post(
        f"/api/case-sessions/{session.id}/mapping-review/accept",
        json={
            "picks": [
                {
                    "kind": "node",
                    "node_name": "has_diabetes",
                    "unknown": True,
                    "candidate_set_hash": digest,
                }
            ]
        },
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "has_diabetes"
    clear_case_sessions()
