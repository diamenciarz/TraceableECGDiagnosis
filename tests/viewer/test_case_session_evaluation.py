"""STA-232: case-session evaluation payload for Wiki Signal and Rule Cards."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.case_session import start_case_session


def _meta(_session) -> dict:
    return {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]}


def _delineation_payload() -> dict[str, dict[str, list[int]]]:
    return {"II": {"P_peaks": [12], "R_peaks": [40], "T_peaks": [80]}}


def _fake_eval(**_kwargs):
    delineation = _delineation_payload()
    return {
        "signal": {
            "signal_id": "uploaded:demo/case",
            "source_kind": "uploaded",
            "label": "case",
            "sampling_rate": 100,
            "lead_order": ["II"],
            "data": {"II": [0.0] * 200},
            "delineation": dict(delineation),
            "heartbeat_boundaries": [0, 200],
            "n_samples": 200,
        },
        "rules": {
            "visualization": [
                {"rule_name": "rule_a", "triggered_symptoms": []},
                {"rule_name": "rule_b", "triggered_symptoms": []},
            ],
        },
        "diagnosis_ranking": [{"name": "DxA"}],
    }


def _start_with_graph_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs):
    monkeypatch.setattr("app.signal_service.evaluate_signal_against_graph", _fake_eval)

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    defaults = dict(
        patient_id="p1",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        evaluate_fn=None,
        synchronous=True,
    )
    defaults.update(kwargs)
    return start_case_session(**defaults)


def test_evaluation_empty_when_math_uses_candidate_stub(tmp_path: Path):
    from app.main import app

    session = _start_with_graph_eval(tmp_path, monkeypatch)
    client = TestClient(app)
    response = client.get(f"/api/case-sessions/{session.id}/evaluation")
    assert response.status_code == 200
    body = response.json()
    assert body["signal"]["delineation"]["II"]["P_peaks"] == [12]
    assert len(body["rules"]["visualization"]) == 2


def test_evaluation_empty_when_math_uses_candidate_stub(tmp_path: Path):
    from app.main import app

    def evaluate_fn(_session):
        return {"candidates": [{"id": "STEMI", "math_status": "present"}]}

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = start_case_session(
        patient_id="p1",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        evaluate_fn=evaluate_fn,
        synchronous=True,
    )
    client = TestClient(app)
    assert client.get(f"/api/case-sessions/{session.id}/evaluation").status_code == 404
