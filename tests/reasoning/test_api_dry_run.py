"""STA-129: start V5 through the viewer API with only the model faked."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS, clear_cache
from app.main import app
from app.reasoning_service import _execute_run
from symptom_detection.rule_cache import clear_rule_cache
from graph_building.continuation import write_continuation
from ecgpipeline.step_records import execution_rows
from reasoning.harness import (
    BEATS_WINDOW_SIGNAL_ID,
    LONG_QT_ID,
    RBBB_ID,
    STEMI_ID,
    ZERO_BEAT_SIGNAL_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    beats_window_fixture,
    zero_beat_039c_fixture,
    zero_beat_idle_script,
    zero_beat_submit_script,
)
from reasoning.case_builder import RULE_STATUS_NOT_EVALUABLE
from reasoning.decide import DECIDED_BY_AGENT
from reasoning.preclose import DECIDED_BY_CODE, STATUS_ABSENT, STATUS_UNDETERMINED
from reasoning.report_fallback import report_is_submitted
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)
from reasoning.seed import MissingWindowInput, WindowInputs, load_window_inputs, parse_slot_range, seed_reasoning_run
from run_records.log import read_run_log

REPO_ROOT = Path(__file__).resolve().parents[2]
VIEWER_API = REPO_ROOT / "apps" / "viewer" / "src" / "services" / "api.ts"
VIEWER_WINDOW = REPO_ROOT / "apps" / "viewer" / "src" / "components" / "DiagnosisReasoningWindow.tsx"
client = TestClient(app)

# Same selected window as DiagnosisReasoningWindow.test.tsx fresh V5 Start.
FRESH_WINDOW_START = 0
FRESH_WINDOW_END = 5000
DEMO_GRAPH_PATH = "demo/Graph.graphml"

VIEWER_START_FIELDS = (
    "agent",
    "graph_run_key",
    "kind",
    "dataset",
    "name",
    "recording_id",
    "graph_path",
    "slot_range",
    "operator_goal",
)


@pytest.fixture
def reasoning_root(tmp_path, monkeypatch):
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    yield root
    from app import reasoning_service

    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


@pytest.fixture(autouse=True)
def _clear_live_runs():
    from app import reasoning_service

    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()
    yield
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


def _graph_run_key(graph_path: str) -> str:
    """Mirror ``graphRunKey`` in ``DiagnosisReasoningWindow.tsx``."""
    path = str(graph_path or "").replace("\\", "/")
    if not path:
        return ""
    parts = path.split("/")
    if len(parts) == 2 and parts[1] == "Graph.graphml":
        return parts[0]
    return parts[0] or path


def _signal_run_parts(signal_id: str) -> dict[str, str]:
    """Mirror ``signalRunParts`` in ``DiagnosisReasoningWindow.tsx``."""
    raw = str(signal_id or "").strip()
    if not raw:
        return {"kind": "offline", "dataset": "default", "name": "window"}
    colon = raw.find(":")
    if colon < 0:
        return {"kind": "offline", "dataset": "default", "name": raw}
    kind = raw[:colon] or "uploaded"
    rest = raw[colon + 1 :]
    slash = rest.find("/")
    if slash >= 0:
        return {"kind": kind, "dataset": rest[:slash], "name": rest[slash + 1 :]}
    return {"kind": kind, "dataset": "default", "name": rest}


def _slot_range_from_window(start: float | int | None, end: float | int | None) -> str:
    """Mirror ``slotRangeFromWindow`` in ``DiagnosisReasoningWindow.tsx``."""
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        return ""
    if isinstance(start, bool) or isinstance(end, bool):
        return ""
    if not math.isfinite(start) or not math.isfinite(end):
        return ""
    return f"{start}-{end}"


def _start_body(
    *,
    recording_id: str,
    graph_path: str = DEMO_GRAPH_PATH,
    window_start: int = FRESH_WINDOW_START,
    window_end: int = FRESH_WINDOW_END,
) -> dict:
    """POST JSON ``onStart`` sends through ``startReasoningRun`` on a fresh V5 Start."""
    return {
        "agent": "V8",
        "graph_run_key": _graph_run_key(graph_path),
        **_signal_run_parts(recording_id),
        "recording_id": recording_id,
        "graph_path": graph_path,
        "slot_range": _slot_range_from_window(window_start, window_end),
        "operator_goal": "",
        "cost_limit_usd": 2.0,
    }


def _inputs_from_fixture(
    fixture,
    *,
    beats=None,
    slot_range: str | None = None,
    delineation_status: str | None = None,
) -> WindowInputs:
    window_beats = beats if beats is not None else (list(fixture.beats) if fixture.beats is not None else [])
    return WindowInputs(
        graph=fixture.graph,
        visualization=list(fixture.visualization),
        beats=window_beats,
        labels=fixture.labels,
        documents=fixture.documents,
        node_history=fixture.node_history,
        signal_id=fixture.signal_id,
        fs=fixture.fs,
        graph_path=DEMO_GRAPH_PATH,
        slot_range=slot_range if slot_range is not None else _slot_range_from_window(FRESH_WINDOW_START, FRESH_WINDOW_END),
        delineation_status=str(delineation_status or "").strip(),
    )


def _patch_window(monkeypatch, inputs: WindowInputs) -> None:
    monkeypatch.setattr("reasoning.seed.load_window_inputs", lambda **_kwargs: inputs)


def _install_idle_phase_models(monkeypatch) -> None:
    """Phase models go in through the package arguments, not a model-type swap."""
    import inspect

    from app import reasoning_service
    from reasoning.context_tabs import IdleContextTabsModel
    from reasoning.qualifier_eval import IdleQualifierEvalModel
    from reasoning.signal_check import IdleSignalCheckModel

    real = reasoning_service.load_package_run

    def load(agent_name: str):
        fn = real(agent_name)
        accepted = inspect.signature(fn).parameters

        def run(*args, **kwargs):
            if "signal_check_llm" in accepted and kwargs.get("signal_check_llm") is None:
                kwargs["signal_check_llm"] = IdleSignalCheckModel()
            if "qualifier_eval_llm" in accepted and kwargs.get("qualifier_eval_llm") is None:
                kwargs["qualifier_eval_llm"] = IdleQualifierEvalModel()
            if "context_tabs_llm" in accepted and kwargs.get("context_tabs_llm") is None:
                kwargs["context_tabs_llm"] = IdleContextTabsModel()
            return fn(*args, **kwargs)

        return run

    monkeypatch.setattr(reasoning_service, "load_package_run", load)


def _patch_scripted_run(monkeypatch, responses) -> None:
    monkeypatch.setattr(
        "app.reasoning_service.LLM_FACTORY",
        lambda: ScriptedChatModel(responses=list(responses)),
    )
    _install_idle_phase_models(monkeypatch)
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)


def _run_id(recording_id: str, graph_path: str = DEMO_GRAPH_PATH, agent: str = "V8") -> str:
    parts = _signal_run_parts(recording_id)
    version = str(agent or "V8").strip() or "V8"
    return f"{_graph_run_key(graph_path)}/{parts['kind']}/{parts['dataset']}/{parts['name']}/{version}"


def test_viewer_start_reasoning_run_route_and_params():
    text = VIEWER_API.read_text(encoding="utf-8")
    agents = text.split("export async function fetchReasoningAgents", 1)[1]
    agents = agents.split("export async function", 1)[0]
    assert "preview: false" in agents
    assert "export async function startReasoningRun" in text
    block = text.split("export async function startReasoningRun", 1)[1]
    block = block.split("export async function", 1)[0]
    assert 'client.post("/api/reasoning/runs"' in block
    for field in VIEWER_START_FIELDS:
        assert field in block
    assert "startReasoningRun" in text
    assert "continueReasoningRun" in text
    continue_block = text.split("export async function continueReasoningRun", 1)[1]
    continue_block = continue_block.split("export async function", 1)[0]
    assert "/api/reasoning/runs/" in continue_block
    assert "/continue" in continue_block


def test_viewer_fresh_v5_start_posts_start_reasoning_run():
    """The window's fresh Start (no run path) must hit /api/reasoning, not /api/signals/reason."""
    text = VIEWER_WINDOW.read_text(encoding="utf-8")
    assert "export function usesReasoningRunState" in text
    assert "startReasoningRun({" in text
    assert "graphRunKey: graphRunKey(graphPath)" in text
    assert "...signalRunParts(signalId)" in text
    assert "recordingId: signalId" in text
    assert "slotRange: slotRangeFromWindow(windowStartSample, windowEndSample)" in text
    assert "runLiveSession(" in text
    assert "liveSessionIdFromSignal" in text
    assert 'data-testid="run-reasoning"' in text
    assert "Run reasoning" not in text
    body = _start_body(recording_id=ZERO_BEAT_SIGNAL_ID)
    assert body["agent"] == "V8"
    assert body["graph_run_key"] == "demo"
    assert body["kind"] == "uploaded"
    assert body["dataset"] == "demo"
    assert body["name"] == "zero_beat_039c"
    assert body["recording_id"] == ZERO_BEAT_SIGNAL_ID
    assert body["graph_path"] == DEMO_GRAPH_PATH
    assert body["slot_range"] == "0-5000"
    assert "0-10s" not in body["slot_range"]


def test_parse_slot_range_uses_sample_span_from_fresh_start():
    assert parse_slot_range("0-5000", n_samples=20_000, fs=1000) == (0, 5000)
    assert parse_slot_range("0-10s", n_samples=20_000, fs=1000) == (0, 10_000)
    assert parse_slot_range("samples:100-600", n_samples=20_000, fs=1000) == (100, 600)


def test_missing_graph_names_the_input():
    with pytest.raises(MissingWindowInput) as caught:
        load_window_inputs(graph_path="", graph_run_key="")
    assert caught.value.name == "graph"
    assert "graph" in str(caught.value).lower()


def test_api_start_zero_beat_fixture_reaches_submitted_report(reasoning_root, monkeypatch):
    fixture = zero_beat_039c_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=[]))
    _patch_scripted_run(monkeypatch, zero_beat_submit_script())
    body = _start_body(recording_id=ZERO_BEAT_SIGNAL_ID)
    response = client.post("/api/reasoning/runs", json=body)
    assert response.status_code == 200, response.text
    assert "Case store is empty" not in response.text
    run_id = _run_id(ZERO_BEAT_SIGNAL_ID)
    assert response.json()["id"] == run_id

    case = client.get("/api/reasoning/case", params={"path": run_id})
    assert case.status_code == 200
    payload = case.json()
    assert payload["candidates"]
    assert payload["evaluability"]["analysable_beats"] == 0

    coverage = client.get("/api/reasoning/coverage", params={"path": run_id})
    assert coverage.status_code == 200
    rows = coverage.json()["ledger_rows"]
    assert rows
    assert any(row.get("decided_by") == DECIDED_BY_CODE for row in rows)

    report = client.get("/api/reasoning/report", params={"path": run_id})
    assert report.status_code == 200
    body_report = report.json()
    assert body_report["submitted"] is True
    assert body_report.get("document")


def test_api_start_beats_window_reaches_fallback_report(reasoning_root, monkeypatch):
    fixture = beats_window_fixture()
    _patch_window(
        monkeypatch,
        _inputs_from_fixture(fixture, beats=list(fixture.beats or [])),
    )
    _patch_scripted_run(monkeypatch, zero_beat_idle_script())
    body = _start_body(recording_id=BEATS_WINDOW_SIGNAL_ID)
    response = client.post("/api/reasoning/runs", json=body)
    assert response.status_code == 200, response.text
    assert "Case store is empty" not in response.text
    run_id = _run_id(BEATS_WINDOW_SIGNAL_ID)

    case = client.get("/api/reasoning/case", params={"path": run_id})
    assert case.status_code == 200
    payload = case.json()
    assert payload["candidates"]
    assert payload["evaluability"]["analysable_beats"] == 3

    coverage = client.get("/api/reasoning/coverage", params={"path": run_id})
    rows = {row["diagnosis"]: row for row in coverage.json()["ledger_rows"]}
    assert rows
    assert any(row.get("decided_by") == DECIDED_BY_CODE for row in rows.values())

    report = client.get("/api/reasoning/report", params={"path": run_id})
    assert report.status_code == 200
    body_report = report.json()
    submitted = bool(body_report.get("submitted"))
    sections = (body_report.get("document") or {}).get("sections") or []
    store = ReasoningRunState.load(reasoning_root.joinpath(*run_id.split("/")), register=False, acquire_lock=False)
    try:
        report_store = store.read().payload(REPORT_STORE)
        fallback = bool(report_store.get("incomplete")) and not report_is_submitted(report_store)
        case_store = store.read().payload(CASE_STORE)
        assert case_store.get("candidates")
        ledger = store.read().payload(LEDGER_STORE)
        assert ledger.get("rows")
    finally:
        discard_reasoning_run_state(store.run_dir)
    assert submitted or fallback or sections


def test_continue_seeds_when_case_is_empty(reasoning_root, monkeypatch):
    fixture = zero_beat_039c_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=[]))
    _patch_scripted_run(monkeypatch, zero_beat_idle_script())
    run_id = _run_id(ZERO_BEAT_SIGNAL_ID)
    run_dir = reasoning_root.joinpath(*run_id.split("/"))
    run_dir.mkdir(parents=True, exist_ok=True)
    write_continuation(
        run_dir,
        status="stopped",
        agent_name="V8",
        note="empty case",
        extra={
            "recording_id": ZERO_BEAT_SIGNAL_ID,
            "graph_path": DEMO_GRAPH_PATH,
            "graph_run_key": _graph_run_key(DEMO_GRAPH_PATH),
            "slot_range": _slot_range_from_window(FRESH_WINDOW_START, FRESH_WINDOW_END),
        },
    )
    response = client.post(f"/api/reasoning/runs/{run_id}/continue", json={"agent": "V8"})
    assert response.status_code == 200, response.text
    case = client.get("/api/reasoning/case", params={"path": run_id})
    assert case.status_code == 200
    assert case.json()["candidates"]
    coverage = client.get("/api/reasoning/coverage", params={"path": run_id})
    assert coverage.json()["ledger_rows"]


def test_api_start_shows_delineation_missing_note(reasoning_root, tmp_path, monkeypatch):
    """Synthetic beats + empty delineator: V5 start reports delineation missing, not 0 beats."""
    from symptom_detection import delineation_cache as delin_mod
    from app import reasoning_cache as reason_mod
    from symptom_detection import rule_cache as rule_mod

    graph_root = tmp_path / "graphs"
    uploaded = tmp_path / "uploaded"
    signals = tmp_path / "signals"
    signals.mkdir()
    fs = 100
    n_samples = 1000
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    channel = np.zeros(n_samples, dtype=np.float64)
    for sample in range(fs // 2, n_samples, fs):
        channel[sample] = 1.0
    folder = uploaded / "demo" / "spiky_missing"
    folder.mkdir(parents=True)
    np.save(folder / "signal.npy", np.vstack([channel] * 12))
    (folder / "label.json").write_text(
        json.dumps({"fs": fs, "channels": leads, "record_id": "spiky_missing"}),
        encoding="utf-8",
    )
    graph_file = graph_root / "demo" / "Graph.graphml"
    graph_file.parent.mkdir(parents=True)
    nx.write_graphml(zero_beat_039c_fixture().graph, graph_file)

    class _Settings:
        graph_root_resolved = graph_root
        signal_root_resolved = signals
        uploaded_signal_root_resolved = uploaded

    class _Delineator:
        def delineate(self, payload):
            return payload, []

    monkeypatch.setattr("reasoning.seed._settings", lambda: _Settings())
    monkeypatch.setattr(
        "symptom_detection.signal_eval.get_delineator",
        lambda _strategy=None: (_Delineator(), "FakeStrategy"),
    )
    monkeypatch.setattr("symptom_detection.signal_eval.rule_patient", lambda *_args, **_kwargs: ("", {}))
    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "generated" / "delineation")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "generated" / "rules")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "generated" / "reasoning")
    clear_cache()
    clear_rule_cache()
    _patch_scripted_run(monkeypatch, zero_beat_idle_script())

    recording_id = "uploaded:demo/spiky_missing"
    body = _start_body(recording_id=recording_id)
    response = client.post("/api/reasoning/runs", json=body)
    assert response.status_code == 200, response.text
    run_id = _run_id(recording_id)
    case = client.get("/api/reasoning/case", params={"path": run_id})
    assert case.status_code == 200
    payload = case.json()
    facts = payload.get("case_facts") or payload["evaluability"].get("case_facts") or []
    assert DELINEATION_MISSING_STATUS in facts
    assert not any("0 analysable beats" in str(fact) for fact in facts)
    assert payload["evaluability"]["delineation_status"] == DELINEATION_MISSING_STATUS
    assert payload["evaluability"]["analysable_beats"] == 0

    report = client.get("/api/reasoning/report", params={"path": run_id})
    assert report.status_code == 200, report.text
    tech = _document_section(report.json(), "technical_quality")
    body_text = str(tech.get("body") or "")
    assert DELINEATION_MISSING_STATUS in body_text
    assert "beat-based criteria could not be checked" in body_text
    assert "0 analysable beats" not in body_text


def test_api_delineation_missing_preclose_caveat_claim(reasoning_root, monkeypatch):
    """POST /api/reasoning/runs: pre-close caveat text when delineation is missing."""
    fixture = zero_beat_039c_fixture()
    inputs = _inputs_from_fixture(
        fixture,
        beats=[],
        delineation_status=DELINEATION_MISSING_STATUS,
    )
    _patch_window(monkeypatch, inputs)
    _patch_scripted_run(monkeypatch, zero_beat_idle_script())
    body = _start_body(recording_id=ZERO_BEAT_SIGNAL_ID)
    response = client.post("/api/reasoning/runs", json=body)
    assert response.status_code == 200, response.text
    run_id = _run_id(ZERO_BEAT_SIGNAL_ID)

    store = ReasoningRunState.load(
        reasoning_root.joinpath(*run_id.split("/")),
        register=False,
        acquire_lock=False,
    )
    try:
        ledger = store.read().payload(LEDGER_STORE)
        evidence = store.read().payload(EVIDENCE_STORE)
        items = evidence.get("items") if isinstance(evidence.get("items"), dict) else {}
        preclosed = [
            row
            for row in (ledger.get("rows") or {}).values()
            if isinstance(row, dict) and row.get("decided_by") == DECIDED_BY_CODE
        ]
        assert preclosed
        caveat_claims = [
            str(items[eid].get("claim") or "")
            for row in preclosed
            for eid in row.get("evidence_ids") or []
            if eid in items and items[eid].get("direction") == "caveat"
        ]
        assert caveat_claims
        assert all("0 analysable beats" not in claim for claim in caveat_claims)
        assert all(DELINEATION_MISSING_STATUS in claim for claim in caveat_claims)
        assert all("criterion could not be checked" in claim for claim in caveat_claims)
    finally:
        discard_reasoning_run_state(store.run_dir)


def _beats_window_report_script():
    """Write Findings with widgets and a Conclusion that names the present diagnosis."""
    return [
        ai_tool_call(
            "inspect_diagnosis",
            {"diagnoses": [STEMI_ID, LONG_QT_ID, RBBB_ID]},
            thought="Read the rows.",
            call_id="g-inspect",
        ),
        ai_tool_call(
            "missing_info",
            {"diagnosis": LONG_QT_ID},
            thought="Patient field still open.",
            call_id="g-missing",
        ),
        ai_tool_call(
            "decide",
            {"diagnosis": LONG_QT_ID, "status": "undetermined", "missing": ["age"]},
            thought="Leave Long_QT undetermined.",
            call_id="g-decide",
        ),
        ai_tool_call(
            "write_report",
            {
                "section": "conclusion",
                "markdown": (
                    f"[[{STEMI_ID}]]. ST elevation. "
                    "{{gauge feature=qrs_duration lead=V1}} "
                    "{{strip lead=V1 beats=0-2}} "
                    "{{trend feature=qt_interval range=all}} "
                    "{{missing diagnosis=Long_QT}}."
                ),
            },
            thought="Conclusion with widgets (Findings is code-derived).",
            call_id="g-conclusion",
        ),
        ai_tool_call("submit_report", {}, thought="Commit.", call_id="g-submit"),
        ai_stop("Submitted."),
    ]


def _document_section(payload: dict, section_id: str) -> dict:
    for row in (payload.get("document") or {}).get("sections") or []:
        if isinstance(row, dict) and row.get("id") == section_id:
            return row
    raise AssertionError(f"missing report section {section_id} in {payload}")


def test_api_dry_run_computed_wnl_and_named_measurements(reasoning_root, monkeypatch):
    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    _patch_scripted_run(monkeypatch, _beats_window_report_script())
    body = _start_body(recording_id=BEATS_WINDOW_SIGNAL_ID)
    started = client.post("/api/reasoning/runs", json=body)
    assert started.status_code == 200, started.text
    run_id = _run_id(BEATS_WINDOW_SIGNAL_ID)
    report = client.get("/api/reasoning/report", params={"path": run_id})
    assert report.status_code == 200
    payload = report.json()
    assert payload["submitted"] is True
    wnl = _document_section(payload, "within_normal_limits")
    assert "rate, PR, axis, QT" not in str(wnl.get("body") or "")
    assert "QRS" in str(wnl.get("body") or "")
    assert "Not computed by the pipeline" in str(wnl.get("body") or "")
    measurements = _document_section(payload, "measurements")
    body_text = str(measurements.get("body") or "")
    assert "delineation stamp missing" in body_text
    assert "| QRS |" in body_text
    assert "ST_deviation" not in body_text


def test_api_dry_run_conclusion_evidence_fold_and_collapsed_excluded(reasoning_root, monkeypatch):
    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    _patch_scripted_run(monkeypatch, _beats_window_report_script())
    started = client.post("/api/reasoning/runs", json=_start_body(recording_id=BEATS_WINDOW_SIGNAL_ID))
    assert started.status_code == 200, started.text
    run_id = _run_id(BEATS_WINDOW_SIGNAL_ID)
    payload = client.get("/api/reasoning/report", params={"path": run_id}).json()
    conclusion = _document_section(payload, "conclusion")
    fold_ids = [fold.get("id") for fold in conclusion.get("folds") or []]
    assert "conclusion_STEMI" in fold_ids
    evidence_fold = next(fold for fold in conclusion["folds"] if fold["id"] == "conclusion_STEMI")
    assert evidence_fold.get("open") is False
    assert evidence_fold.get("body")
    assert evidence_fold.get("folds")
    excluded = _document_section(payload, "considered_excluded")
    assert excluded.get("body") == "1 ruled out"
    ruled = (excluded.get("folds") or [])[0]
    assert ruled.get("open") is False
    assert "qrs" in str(ruled.get("body") or "").lower()
    assert "120" in str(ruled.get("body") or "")


def test_api_dry_run_widget_payloads_are_filled(reasoning_root, monkeypatch):
    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    _patch_scripted_run(monkeypatch, _beats_window_report_script())
    started = client.post("/api/reasoning/runs", json=_start_body(recording_id=BEATS_WINDOW_SIGNAL_ID))
    assert started.status_code == 200, started.text
    run_id = _run_id(BEATS_WINDOW_SIGNAL_ID)
    payload = client.get("/api/reasoning/report", params={"path": run_id}).json()
    findings = _document_section(payload, "conclusion")
    widgets = findings.get("widgets") or []
    by_type = {item["block"]["type"]: item for item in widgets if isinstance(item, dict)}
    assert by_type["gauge"]["block"]["value"] == 80
    assert by_type["gauge"]["block"]["threshold"] == 120
    assert by_type["gauge"]["not_measured"] is False
    assert by_type["trend"]["block"]["points"]
    assert by_type["strip"]["block"]["feature_values"]
    entries = by_type["missing"]["block"].get("entries") or []
    assert entries
    assert entries[0].get("diagnosis") == LONG_QT_ID


def test_seed_reasoning_run_accepts_zero_beats(tmp_path):
    fixture = zero_beat_039c_fixture()
    state = seed_reasoning_run(
        tmp_path / "direct",
        graph=fixture.graph,
        visualization=fixture.visualization,
        beats=[],
        signal_id=fixture.signal_id,
    )
    try:
        case = state.read().payload(CASE_STORE)
        assert case["candidates"]
        assert case["evaluability"]["analysable_beats"] == 0
        rows = state.read().payload(LEDGER_STORE).get("rows") or {}
        assert rows
        assert any(row.get("decided_by") == DECIDED_BY_CODE for row in rows.values())
    finally:
        discard_reasoning_run_state(state.run_dir)


def _rbbb_missing_inputs_window() -> WindowInputs:
    """Beats-window case where RBBB's own rule is not evaluable and STEMI's is."""
    fixture = beats_window_fixture()
    visualization = []
    for rule in fixture.visualization:
        row = dict(rule)
        if row.get("rule_name") == "rbbb_rule":
            row["missing_inputs"] = ["qrs_duration_lead_V1"]
        visualization.append(row)
    return WindowInputs(
        graph=fixture.graph,
        visualization=visualization,
        beats=list(fixture.beats or []),
        labels=fixture.labels,
        documents=fixture.documents,
        node_history=fixture.node_history,
        signal_id=fixture.signal_id,
        fs=fixture.fs,
        graph_path=DEMO_GRAPH_PATH,
        slot_range=_slot_range_from_window(FRESH_WINDOW_START, FRESH_WINDOW_END),
    )


def _reopen_then_absent_script() -> list:
    """Reopen a not-evaluable row, try absent via an unrelated evaluated Rule, then undetermined."""
    return [
        ai_tool_call(
            "decide",
            {"diagnosis": RBBB_ID, "status": "open"},
            thought="Reopen the pre-closed not-evaluable row.",
            call_id="h-reopen",
        ),
        ai_tool_call(
            "decide",
            {
                "diagnosis": RBBB_ID,
                "status": "absent",
                "evidence_items": [
                    {
                        "direction": "against",
                        "claim": "QRS is not wide",
                        "refs": ["rule:stemi_rule@all"],
                    }
                ],
            },
            thought="Cite an unrelated evaluated Rule and mark the row absent.",
            call_id="h-absent",
        ),
        ai_tool_call(
            "decide",
            {
                "diagnosis": RBBB_ID,
                "status": "undetermined",
                "evidence_items": [
                    {
                        "direction": "caveat",
                        "claim": "no analysable beats",
                        "refs": ["rule:rbbb_rule@all"],
                    }
                ],
            },
            thought="Leave the not-evaluable row undetermined.",
            call_id="h-undetermined",
        ),
        ai_stop("Stopped after undetermined."),
    ]


def _walk_ledger_history(row: dict | None) -> list[dict]:
    seen: list[dict] = []
    current = row if isinstance(row, dict) else None
    while isinstance(current, dict):
        seen.append(current)
        previous = current.get("previous")
        current = previous if isinstance(previous, dict) else None
    return seen


VALUE_EMBED = "{{value feature=qrs_duration lead=V1}}"
# Findings is code-derived (STA-475), so the number and beats checks run on the Conclusion.
_LEAD_IN = f"[[{STEMI_ID}]]. "
_BAD_FINDINGS = _LEAD_IN + "QRS duration is 200 ms {{strip lead=V1 beats=9-12}}."
_GOOD_FINDINGS = _LEAD_IN + f"QRS duration is {VALUE_EMBED} {{{{strip lead=V1 beats=0-2}}}}."


def _mistyped_number_then_embed_script() -> list:
    """Write a bad report (mistyped number + out-of-window beats), then recover with the value embed."""
    return [
        ai_tool_call(
            "decide",
            {
                "diagnosis": LONG_QT_ID,
                "status": "undetermined",
                "missing": ["age"],
            },
            thought="Leave the patient-gated row undetermined.",
            call_id="h-undetermined",
        ),
        ai_tool_call(
            "write_report",
            {"section": "conclusion", "markdown": _BAD_FINDINGS},
            thought="Write Findings with a mistyped number and an out-of-window strip.",
            call_id="h-findings-bad",
        ),
        ai_tool_call(
            "write_report",
            {"section": "conclusion", "markdown": _LEAD_IN + "QRS duration is 200 ms {{strip lead=V1 beats=0-2}}."},
            thought="Retry with in-window beats but the mistyped number still present.",
            call_id="h-findings-number",
        ),
        ai_tool_call(
            "write_report",
            {"section": "conclusion", "markdown": _GOOD_FINDINGS},
            thought="Write the Conclusion with the value embed.",
            call_id="h-findings",
        ),
        ai_tool_call(
            "submit_report",
            {},
            thought="Commit after checks.",
            call_id="h-submit",
        ),
        ai_stop("Submitted."),
    ]


def test_api_report_mistyped_number_and_out_of_window_beats_then_value_embed(
    reasoning_root, monkeypatch
):
    """Start through POST /api/reasoning/runs; a mistyped number and out-of-window beats are rejected."""
    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    _patch_scripted_run(monkeypatch, _mistyped_number_then_embed_script())
    body = _start_body(recording_id=BEATS_WINDOW_SIGNAL_ID)
    response = client.post("/api/reasoning/runs", json=body)
    assert response.status_code == 200, response.text
    run_id = _run_id(BEATS_WINDOW_SIGNAL_ID)

    store = ReasoningRunState.load(
        reasoning_root.joinpath(*run_id.split("/")),
        register=False,
        acquire_lock=False,
    )
    try:
        log_rows = execution_rows(store.run_dir)
        write_results = [
            str(row.get("body") or "")
            for row in log_rows
            if row.get("kind") == "tool_result" and row.get("name") == "write_report"
        ]
        assert any("Error: beats:" in body and "outside the window" in body for body in write_results)
        assert any("Error: value:" in body and VALUE_EMBED in body for body in write_results)
        assert any(
            "not saved" not in body and not body.startswith("Error:")
            for body in write_results
        )

        checks = store.read().payload(CHECKS_STORE)
        failures = [str(row.get("error") or "") for row in (checks.get("failures") or []) if isinstance(row, dict)]
        assert any("outside the window" in error for error in failures)
        assert any(VALUE_EMBED in error for error in failures)

        report = store.read().payload(REPORT_STORE)
        findings = ((report.get("sections") or {}).get("conclusion") or {}).get("markdown") or ""
        assert VALUE_EMBED in findings
        assert "200" not in findings
        assert report.get("submitted") is True
        preview = ((report.get("sections") or {}).get("conclusion") or {}).get("preview") or ""
        assert "80" in preview
        assert "ms" in preview
    finally:
        discard_reasoning_run_state(store.run_dir)


def test_api_reopen_then_absent_on_not_evaluable_row_is_rejected(reasoning_root, monkeypatch):
    """Start through POST /api/reasoning/runs; citing an unrelated evaluated Rule cannot mark absent."""
    inputs = _rbbb_missing_inputs_window()
    _patch_window(monkeypatch, inputs)
    _patch_scripted_run(monkeypatch, _reopen_then_absent_script())
    body = _start_body(recording_id=BEATS_WINDOW_SIGNAL_ID)
    response = client.post("/api/reasoning/runs", json=body)
    assert response.status_code == 200, response.text
    run_id = _run_id(BEATS_WINDOW_SIGNAL_ID)

    coverage = client.get("/api/reasoning/coverage", params={"path": run_id})
    assert coverage.status_code == 200
    rows = {row["diagnosis"]: row for row in coverage.json()["ledger_rows"]}
    assert rows[RBBB_ID]["status"] == STATUS_UNDETERMINED
    assert rows[RBBB_ID]["decided_by"] == DECIDED_BY_AGENT

    store = ReasoningRunState.load(
        reasoning_root.joinpath(*run_id.split("/")),
        register=False,
        acquire_lock=False,
    )
    try:
        ledger_row = store.read().payload(LEDGER_STORE)["rows"][RBBB_ID]
        assert ledger_row["status"] == STATUS_UNDETERMINED
        assert ledger_row["decided_by"] == DECIDED_BY_AGENT
        history = _walk_ledger_history(ledger_row)
        assert all(item.get("status") != STATUS_ABSENT for item in history)
        log_rows = execution_rows(store.run_dir)
        decide_results = [
            str(row.get("body") or "")
            for row in log_rows
            if row.get("kind") == "tool_result" and row.get("name") == "decide"
        ]
        assert any(body.startswith("Error: status:") for body in decide_results)
        assert any("cannot be absent" in body for body in decide_results)
        assert any('"status": "undetermined"' in body for body in decide_results)
        case = store.read().payload(CASE_STORE)
        rbbb_eval = ((case.get("evaluability") or {}).get("rules") or {}).get("rbbb_rule") or {}
        stemi_eval = ((case.get("evaluability") or {}).get("rules") or {}).get("stemi_rule") or {}
        assert rbbb_eval.get("status") == RULE_STATUS_NOT_EVALUABLE
        assert stemi_eval.get("status") != RULE_STATUS_NOT_EVALUABLE
    finally:
        discard_reasoning_run_state(store.run_dir)


def test_api_start_noisy_leads_appear_on_case(reasoning_root, monkeypatch):
    fixture = beats_window_fixture()
    viz = []
    for rule in fixture.visualization:
        item = dict(rule)
        traces = []
        for trace in item.get("triggered_symptoms") or []:
            copied = dict(trace)
            if "V3" in str(copied.get("node_name") or ""):
                copied["noisy"] = True
            traces.append(copied)
        item["triggered_symptoms"] = traces
        viz.append(item)
    inputs = _inputs_from_fixture(fixture, beats=list(fixture.beats or []))
    inputs.visualization = viz
    inputs.labels = {**(fixture.labels or {}), "channels": ["I", "II", "V1", "V2", "V3"]}
    _patch_window(monkeypatch, inputs)
    _patch_scripted_run(monkeypatch, zero_beat_idle_script())
    body = _start_body(recording_id=BEATS_WINDOW_SIGNAL_ID)
    response = client.post("/api/reasoning/runs", json=body)
    assert response.status_code == 200, response.text
    case = client.get("/api/reasoning/case", params={"path": _run_id(BEATS_WINDOW_SIGNAL_ID)})
    assert case.status_code == 200
    payload = case.json()
    leads = payload["evaluability"]["noisy_leads"]
    assert any("V3" in str(item) and "noisy" in str(item) for item in leads)
    facts = payload.get("case_facts") or payload["evaluability"].get("case_facts") or []
    assert any("noisy or unusable leads" in str(fact) for fact in facts)


def test_api_start_context_reset_writes_handoff_from_ledger(reasoning_root, monkeypatch):
    import reasoning.turn_loop as turn_loop

    real_load = turn_loop.load_package_config

    def tiny(name: str = "V8"):
        cfg = dict(real_load(name) or {})
        cfg["context_length"] = 100
        return cfg

    monkeypatch.setattr("reasoning.turn_loop.load_package_config", tiny)
    monkeypatch.setattr("reasoning.run_package.load_package_config", tiny)
    monkeypatch.setattr(
        "reasoning.context_editing.last_context_usage_of_rows",
        lambda _rows: (120, 100),
    )
    fixture = zero_beat_039c_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=[]))
    _patch_scripted_run(
        monkeypatch,
        [
            ai_tool_call(
                "inspect_diagnosis",
                {"diagnoses": [STEMI_ID, LONG_QT_ID, RBBB_ID]},
                thought="Read the open rows.",
                call_id="h-inspect",
            ),
            ai_stop("Continue after reset."),
        ],
    )
    body = _start_body(recording_id=ZERO_BEAT_SIGNAL_ID)
    response = client.post("/api/reasoning/runs", json=body)
    assert response.status_code == 200, response.text
    run_id = _run_id(ZERO_BEAT_SIGNAL_ID)
    case = client.get("/api/reasoning/case", params={"path": run_id})
    assert case.status_code == 200
    assert case.json()["candidates"]
    run_dir = reasoning_root.joinpath(*run_id.split("/"))
    events = read_run_log(run_dir)
    assert any(
        item.get("event") == "handoff_written" and item.get("source") == "code" for item in events
    )
    assert any(
        item.get("event") == "context_compacted" and item.get("handoff") is True for item in events
    )
    store = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        ledger = store.read().payload(LEDGER_STORE)
        notes = ledger.get("handoffs") or []
        assert notes
        assert notes[-1].get("plan")
        assert notes[-1].get("next_step")
        assert notes[-1].get("open_leanings")
    finally:
        discard_reasoning_run_state(store.run_dir)


TURN1_PROMPT = 1111
TURN2_PROMPT = 2222


def _message_with_usage(message, *, prompt_tokens: int, completion_tokens: int, cost: float):
    meta = dict(getattr(message, "response_metadata", None) or {})
    meta["token_usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost": cost,
    }
    return message.model_copy(
        update={
            "usage_metadata": {
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
            },
            "response_metadata": meta,
        }
    )


def _wait_event(event: threading.Event, *, timeout: float, label: str) -> None:
    if not event.wait(timeout=timeout):
        raise AssertionError(f"timed out waiting for {label}")


def _poll_until(predicate, *, timeout: float = 15.0, interval: float = 0.05, label: str = "condition"):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"timed out waiting for {label}: {last!r}")


def _status_payload(run_id: str) -> dict:
    response = client.get(f"/api/reasoning/runs/{run_id}")
    assert response.status_code == 200, response.text
    return response.json()


def _turn_context_payload(run_id: str, turn: int) -> dict:
    response = client.get(
        "/api/reasoning/turn-context",
        params={"path": run_id, "checkpoint": 0, "turn": turn},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _assert_cost_and_context(
    run_id: str,
    *,
    expected_prompts: list[int],
    running: bool,
):
    payload = _status_payload(run_id)
    if running:
        assert payload["status"] == "running"
    points = [
        row
        for row in payload["cost"]["points"]
        if not row.get("worker_kind")
    ]
    assert [int(row.get("prompt_tokens") or 0) for row in points] == expected_prompts
    for index, row in enumerate(points):
        assert "checkpoint_index" in row
        assert "turn" in row
        assert int(row["checkpoint_index"]) == 0
        assert int(row["turn"]) == index
        assert row.get("estimated_tokens")
    for index, prompt in enumerate(expected_prompts):
        ctx = _turn_context_payload(run_id, index)
        assert ctx["checkpoint"] == 0
        assert ctx["turn"] == index
        assert ctx["prompt_tokens"] == prompt
        assert ctx["items"]


def test_api_dry_run_writes_per_turn_cost_and_context_mid_run(reasoning_root, monkeypatch):
    """STA-138: cost points and turn-context entries appear after each V5 turn."""
    after_turn1 = threading.Event()
    proceed_turn2 = threading.Event()
    after_loop = threading.Event()
    proceed_end = threading.Event()
    worker: dict[str, threading.Thread | None] = {"thread": None}

    real_generate = ScriptedChatModel._generate

    def gated_generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.cursor == 1:
            after_turn1.set()
            _wait_event(proceed_turn2, timeout=30, label="release of turn 2")
        return real_generate(self, messages, stop=stop, run_manager=run_manager, **kwargs)

    monkeypatch.setattr(ScriptedChatModel, "_generate", gated_generate)

    import reasoning.run_package as run_package

    real_loop = run_package.run_turn_loop

    def gated_loop(*args, **kwargs):
        result = real_loop(*args, **kwargs)
        after_loop.set()
        _wait_event(proceed_end, timeout=30, label="release after turn loop")
        return result

    monkeypatch.setattr("reasoning.run_package.run_turn_loop", gated_loop)

    responses = [
        _message_with_usage(
            ai_tool_call(
                "inspect_diagnosis",
                {"diagnoses": [LONG_QT_ID]},
                thought="Read the open row.",
                call_id="c-inspect",
            ),
            prompt_tokens=TURN1_PROMPT,
            completion_tokens=7,
            cost=0.01,
        ),
        _message_with_usage(
            ai_stop("Nothing else this turn."),
            prompt_tokens=TURN2_PROMPT,
            completion_tokens=9,
            cost=0.02,
        ),
    ]
    fake = ScriptedChatModel(responses=responses)
    monkeypatch.setattr("app.reasoning_service.LLM_FACTORY", lambda: fake)
    _install_idle_phase_models(monkeypatch)

    def spawn(*args, **kwargs):
        thread = threading.Thread(
            target=_execute_run,
            args=args,
            kwargs=kwargs,
            daemon=True,
            name="reasoning-sta138",
        )
        worker["thread"] = thread
        thread.start()

    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", spawn)

    fixture = zero_beat_039c_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=[]))
    body = _start_body(recording_id=ZERO_BEAT_SIGNAL_ID)
    try:
        started = client.post("/api/reasoning/runs", json=body)
        assert started.status_code == 200, started.text
        run_id = _run_id(ZERO_BEAT_SIGNAL_ID)
        assert started.json()["status"] == "running"

        _wait_event(after_turn1, timeout=30, label="turn 1 completion")
        _poll_until(
            lambda: len((_status_payload(run_id).get("cost") or {}).get("points") or []) >= 1,
            label="first cost point",
        )
        _assert_cost_and_context(run_id, expected_prompts=[TURN1_PROMPT], running=True)

        proceed_turn2.set()
        _wait_event(after_loop, timeout=30, label="turn 2 completion before run end")
        _assert_cost_and_context(
            run_id,
            expected_prompts=[TURN1_PROMPT, TURN2_PROMPT],
            running=True,
        )

        proceed_end.set()
        thread = worker["thread"]
        assert thread is not None
        thread.join(timeout=30)
        assert not thread.is_alive()
        _assert_cost_and_context(
            run_id,
            expected_prompts=[TURN1_PROMPT, TURN2_PROMPT],
            running=False,
        )
        finished = _status_payload(run_id)
        assert finished["status"] in {"completed", "stopped"}
        assert finished["history"]["checkpoints"]
        assert finished["history"]["checkpoints"][0]["turn_count"] == 2
    finally:
        proceed_turn2.set()
        proceed_end.set()
        thread = worker["thread"]
        if thread is not None:
            thread.join(timeout=30)
