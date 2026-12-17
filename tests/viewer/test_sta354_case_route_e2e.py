"""STA-354: HTTP case route — upload, map, accept, V5 run, report (fake models only)."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.case_session import CaseSession, get_case_session
from app.config import settings
from app.main import app
from app.reasoning_service import _execute_run, _run_dir_for_id
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from mapping.merge import MergeResult, STATUS_CONFLICT
from mapping.pipeline import run_mapping
from mapping.review import mapping_stage_from_disk
from reasoning.context_tabs import IdleContextTabsModel
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, zero_beat_idle_script
from reasoning.read_tools import read_document
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.delineation_cache import clear_cache
from symptom_detection.rule_cache import clear_rule_cache

GRAPH_REL = "sta354.graphml"
STRATEGY = "NeurokitProminence"
FS = 100
N_SAMPLES = 800
N_BEATS = 8
QUOTE_33 = "STA354_DAYS_SINCE_PRIOR_MI_33"
QUOTE_PAIN = "STA354_CHEST_PAIN_ABSENT"
NO_DOCS_FACT = "no uploaded documents for this case"


def _spiky_matrix(n_samples: int, fs: int) -> np.ndarray:
    channel = np.zeros(n_samples, dtype=np.float64)
    period = max(1, int(fs))
    for sample in range(period // 2, n_samples, period):
        channel[sample] = 1.0
        if sample + 1 < n_samples:
            channel[sample + 1] = 0.3
    return np.vstack([channel] * 12)


def _heartbeat_records() -> list[HeartbeatRecord]:
    period = FS
    r0 = period // 2
    half = period // 2
    beats: list[HeartbeatRecord] = []
    for beat_id, sample in enumerate(range(r0, N_SAMPLES, period)):
        beats.append(
            HeartbeatRecord(
                beat_id=beat_id,
                boundary=BeatBoundary(max(0, sample - half), min(N_SAMPLES, sample + half)),
                leads={"II": {"R_peaks": sample}},
            )
        )
    return beats


def _reinfarction_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node(
        "days_since_prior_mi",
        type="Patient",
        datatype="number",
        subject_key="days_since_prior_mi",
        Name="Days Since Prior MI",
    )
    graph.add_node(
        "chest_pain",
        type="Patient",
        datatype="bool",
        subject_key="chest_pain",
        Name="Chest Pain",
    )
    graph.add_node("reinfarction", type="Diagnosis", Name="Reinfarction")
    graph.add_node("recurrent_mi", type="Diagnosis", Name="Recurrent Myocardial Infarction")
    graph.add_node("rule_reinfarction", type="Rule", formula="days_since_prior_mi <= 28")
    graph.add_node(
        "rule_recurrent_mi_epidemiological",
        type="Rule",
        formula="days_since_prior_mi > 28",
    )
    graph.add_edge("days_since_prior_mi", "rule_reinfarction", relationship="triggers")
    graph.add_edge("rule_reinfarction", "reinfarction", relationship="results_in")
    graph.add_edge("days_since_prior_mi", "rule_recurrent_mi_epidemiological", relationship="triggers")
    graph.add_edge("rule_recurrent_mi_epidemiological", "recurrent_mi", relationship="results_in")
    return graph


def _write_graph(graph_root: Path) -> None:
    graph_root.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(_reinfarction_graph(), graph_root / GRAPH_REL)


def _isolate_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from symptom_detection import delineation_cache as delin_mod
    from app import reasoning_cache as reason_mod
    from symptom_detection import rule_cache as rule_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "generated" / "delineation")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "generated" / "rules")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "generated" / "reasoning")
    clear_cache()
    clear_rule_cache()


def _stub_delineator(monkeypatch: pytest.MonkeyPatch, beats: list[HeartbeatRecord]) -> None:
    class _Delineator:
        def delineate(self, payload):
            meta = payload.get("metadata") or {}
            offset = int(meta.get("window_start_sample") or 0)
            channels = payload["channels"]
            n = len(next(iter(channels.values())))
            selected = []
            for beat in beats:
                peak = int(beat.leads["II"]["R_peaks"])
                if offset <= peak < offset + n:
                    rel = peak - offset
                    selected.append(
                        HeartbeatRecord(
                            beat_id=len(selected),
                            boundary=BeatBoundary(
                                max(0, beat.boundary.start - offset),
                                min(n, beat.boundary.end - offset),
                            ),
                            leads={"II": {"R_peaks": rel}},
                        )
                    )
            return payload, selected

    monkeypatch.setattr(
        "app.analysis_job.get_delineator",
        lambda _strategy=None: (_Delineator(), STRATEGY),
    )
    monkeypatch.setattr(
        "app.signal_service.get_delineator",
        lambda _strategy=None: (_Delineator(), STRATEGY),
    )


def _mapping_script(doc_link: str, rows: list[tuple[str, Any, str]]) -> list[Any]:
    messages: list[Any] = [
        ai_tool_call("read_document", {"doc": doc_link, "page": 1}, call_id="read-1"),
    ]
    for index, (node, value, quote) in enumerate(rows, start=1):
        messages.append(
            ai_tool_call(
                "submit_value",
                {
                    "node": node,
                    "value": value,
                    "polarity": "asserted",
                    "quotes": [quote],
                },
                call_id=f"sub-{index}",
            )
        )
    messages.append(ai_stop("done"))
    return messages


def _escalate_conflicts(merged: MergeResult) -> None:
    for row in merged.assignments:
        if str(row.get("status") or "") != STATUS_CONFLICT:
            continue
        subject = str(row.get("subject_key") or "").strip()
        if not subject:
            continue
        merged.resolutions.append(
            {
                "status": "escalated",
                "subject_key": subject,
                "candidate_set_hash": row.get("candidate_set_hash")
                or merged.candidate_set_hashes.get(subject),
                "candidates": list(row.get("candidates") or []),
                "comment": "conflicting document values",
            }
        )


def _mapping_llm_factory() -> Callable[[dict[str, Any]], ScriptedChatModel]:
    quote_24 = QUOTE_33.replace("33", "24")

    def factory(doc: dict[str, Any]) -> ScriptedChatModel:
        link = str(doc.get("link") or "")
        if "clinic" in link:
            return ScriptedChatModel(
                responses=_mapping_script(
                    link,
                    [
                        ("days_since_prior_mi", 33, QUOTE_33),
                        ("chest_pain", False, QUOTE_PAIN),
                    ],
                )
            )
        return ScriptedChatModel(
            responses=_mapping_script(link, [("days_since_prior_mi", 24, quote_24)])
        )

    return factory


def _install_mapping_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    original = CaseSession._run_mapping
    mapping_root = tmp_path / "mapping_runs"

    def _run_mapping(self: CaseSession) -> None:
        if mapping_stage_from_disk(self.patient_id) is None:
            from app.graph_service import validate_graph_path
            from app.patient_assignment import leaf_patient_nodes
            from app.patients import documents_for_signal

            path = validate_graph_path(self.graph_path, self.graph_root)
            nodes = leaf_patient_nodes(path)
            documents = documents_for_signal(
                self.signal_id, self.signal_root, self.uploaded_root
            )
            graph = self.graph if self.graph is not None else nx.read_graphml(path)
            if nodes and documents:
                run_mapping(
                    documents,
                    nodes,
                    llm_factory=_mapping_llm_factory(),
                    page_chars=4000,
                    model="scripted",
                    patient_id=self.patient_id,
                    cache=None,
                    run_root=mapping_root / self.id,
                    lead_runner=_escalate_conflicts,
                    graph=graph,
                )
        original(self)

    monkeypatch.setattr(CaseSession, "_run_mapping", _run_mapping)


def _patch_reasoning(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr(
        "app.reasoning_service.LLM_FACTORY",
        lambda: ScriptedChatModel(responses=list(zero_beat_idle_script())),
    )
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)
    monkeypatch.setattr("reasoning.context_tabs._llm_for_builtin", lambda: IdleContextTabsModel())


def _wait_for(
    client: TestClient,
    session_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout: float = 25.0,
) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] = {}
    while time.time() < deadline:
        response = client.get(f"/api/case-sessions/{session_id}")
        assert response.status_code == 200
        last = response.json()
        if predicate(last):
            return last
        time.sleep(0.05)
    pytest.fail(f"Timed out waiting for session state; last={last}")


def _rule_eval(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = (case.get("evaluability") or {}).get("rules") or {}
    return rows if isinstance(rows, dict) else {}


@pytest.fixture(autouse=True)
def _clear_live_runs():
    from app import reasoning_service

    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()
    yield
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


def test_case_route_upload_session_mapping_accept_reasoning_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    _patch_reasoning(monkeypatch, tmp_path)
    _install_mapping_pipeline(monkeypatch, tmp_path)
    _stub_delineator(monkeypatch, _heartbeat_records())

    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    graphs = tmp_path / "graphs"
    builtin.mkdir()
    uploaded.mkdir()
    _write_graph(graphs)
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)

    client = TestClient(app)
    created = client.post("/api/patients", json={"name": "Sta354"})
    assert created.status_code == 200
    patient_id = created.json()["id"]

    clinic_text = f"Clinic summary. {QUOTE_33}. {QUOTE_PAIN}."
    quote_24 = QUOTE_33.replace("33", "24")
    intake_text = f"Intake form states {quote_24} since the prior MI."
    docs = client.post(
        f"/api/patients/{patient_id}/documents",
        files=[
            ("files", ("clinic.txt", clinic_text.encode(), "text/plain")),
            ("files", ("intake.txt", intake_text.encode(), "text/plain")),
        ],
    )
    assert docs.status_code == 200

    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    buffer = io.BytesIO()
    np.save(buffer, _spiky_matrix(N_SAMPLES, FS))
    upload = client.post(
        "/api/signals/upload",
        params={"patient_id": patient_id},
        files={
            "file": ("ecg.npy", buffer.getvalue(), "application/octet-stream"),
            "metadata": (
                "ecg.json",
                json.dumps({"fs": FS, "channels": leads}),
                "application/json",
            ),
        },
    )
    assert upload.status_code == 200
    signal_id = upload.json()["signal_id"]

    opened = client.post(
        "/api/case-sessions",
        json={
            "patient_id": patient_id,
            "signal_id": signal_id,
            "graph_path": GRAPH_REL,
            "delineation_strategy": STRATEGY,
        },
    )
    assert opened.status_code == 200
    session_id = opened.json()["id"]

    _wait_for(
        client,
        session_id,
        lambda body: body["stages"]["mapping"]["state"] == "action_required",
    )

    review = client.get(f"/api/case-sessions/{session_id}/mapping-review")
    assert review.status_code == 200
    payload = review.json()
    assert payload["escalated"]
    days_row = next(
        item for item in payload["escalated"] if item["node_name"] == "days_since_prior_mi"
    )
    digest = days_row["candidate_set_hash"]
    assert {item["value"] for item in days_row["candidates"]} == {33, 24}

    accepted = client.post(
        f"/api/case-sessions/{session_id}/mapping-review/accept",
        json={
            "picks": [
                {
                    "kind": "node",
                    "node_name": "days_since_prior_mi",
                    "value": 24,
                    "unknown": False,
                    "candidate_set_hash": digest,
                }
            ]
        },
    )
    assert accepted.status_code == 200
    _wait_for(
        client,
        session_id,
        lambda body: body["stages"]["math"]["state"] == "done" and body["run_ready"] is True,
    )

    session = get_case_session(session_id)
    case = session.case if isinstance(session.case, dict) else {}
    assert session.patient_values.get("days_since_prior_mi") == 24
    assert case["beat_index"]["count"] == N_BEATS
    assert case["evaluability"]["analysable_beats"] == N_BEATS
    facts = list(case["evaluability"]["case_facts"])
    assert NO_DOCS_FACT not in facts
    assert "0 analysable beats in the window" not in facts
    doc_names = [
        str(item.get("name") or "")
        for item in (case.get("evaluability") or {}).get("documents") or []
        if isinstance(item, dict)
    ]
    assert "clinic" in doc_names[0].casefold()
    assert json.loads(read_document(case, "clinic"))["text"]

    rules = _rule_eval(case)
    assert rules["rule_reinfarction"]["satisfied"] is True
    assert rules["rule_recurrent_mi_epidemiological"]["satisfied"] is False
    assert rules["rule_reinfarction"].get("unavailable") is not True
    assert rules["rule_reinfarction"]["status"] != "not evaluable"
    reinfarction = next(item for item in case["candidates"] if item["id"] == "reinfarction")
    assert reinfarction["math_status"] == "present"

    run = client.post(
        f"/api/case-sessions/{session_id}/run",
        json={"agent": "V8"},
    )
    assert run.status_code == 200
    run_id = run.json()["reasoning_run_id"]
    assert run_id

    reasoning_case = client.get("/api/reasoning/case", params={"path": run_id})
    assert reasoning_case.status_code == 200
    summary = reasoning_case.json()
    frozen_docs = [
        str(item.get("name") or "")
        for item in (summary.get("evaluability") or {}).get("documents") or []
        if isinstance(item, dict)
    ]
    assert frozen_docs
    assert summary["evaluability"]["analysable_beats"] == N_BEATS
    frozen_facts = list(summary["evaluability"]["case_facts"])
    assert NO_DOCS_FACT not in frozen_facts
    assert "0 analysable beats" not in " ".join(frozen_facts)

    run_dir = _run_dir_for_id(str(run_id))
    loaded = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        frozen = loaded.read().payload(CASE_STORE)
        assert frozen["beat_index"]["count"] == N_BEATS
        assert json.loads(read_document(frozen, "clinic"))["text"]
    finally:
        discard_reasoning_run_state(run_dir)

    report = client.get("/api/reasoning/report", params={"path": run_id})
    assert report.status_code == 200
    report_blob = json.dumps(report.json().get("document") or {})
    assert "no uploaded documents" not in report_blob.casefold()
    assert "0 analysable beats" not in report_blob
