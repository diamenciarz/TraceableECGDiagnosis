"""STA-309: app reasoning runs share the evaluation budget with a $2 default."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage

from app.evaluation_cost import (
    current_budget,
    job_budget,
    load_rows,
    reasoning_run_budget,
)
from app.main import app
from app.reasoning_service import _execute_run
from run_records.money import row_cost_usd
from reasoning.case_builder import MATH_STATUS_PENDING, missing_patient_for_math
from reasoning.harness import (
    BEATS_WINDOW_SIGNAL_ID,
    LONG_QT_ID,
    STEMI_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    beats_window_fixture,
    report_markdown,
    run_dry_v5,
    seed_zero_beat_run,
    zero_beat_submit_script,
)
from reasoning.paths import REPORT_JSON_FILENAME, REPORT_MD_FILENAME
from reasoning.preclose import STATUS_OPEN, STATUS_PRESENT
from reasoning.report_fallback import apply_ledger_fallback_report_if_needed, report_is_submitted
from reasoning.report_render import (
    _candidate_labels,
    _candidate_math_status,
    _ledger_rows,
    build_ledger_fallback_markdown,
)
from reasoning.run_state import (
    CASE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)
from tests.reasoning.test_api_dry_run import (
    _inputs_from_fixture,
    _patch_window,
    _run_id,
    _start_body,
)

client = TestClient(app)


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

CALL_USD = 0.80


def _with_cost(messages: list[BaseMessage], usd: float) -> list[AIMessage]:
    out: list[AIMessage] = []
    for message in messages:
        meta = dict(getattr(message, "response_metadata", None) or {})
        usage = dict(meta.get("token_usage") or {})
        usage["prompt_tokens"] = int(usage.get("prompt_tokens") or 1)
        usage["completion_tokens"] = int(usage.get("completion_tokens") or 1)
        usage["cost"] = float(usd)
        out.append(
            message.model_copy(
                update={"response_metadata": {**meta, "token_usage": usage}}
            )
        )
    return out


def _inspect_script(n: int = 20) -> list[AIMessage]:
    calls = [
        ai_tool_call(
            "decide",
            {
                "diagnosis": STEMI_ID,
                "status": "present",
                "beats": "all",
                "evidence_items": [
                    {
                        "direction": "supports",
                        "claim": "ST elevation meets the STEMI rule on every beat.",
                        "refs": ["rule:stemi_rule@all"],
                    }
                ],
            },
            thought="Mark STEMI present with evidence.",
            call_id="h-decide-stemi",
        )
    ]
    calls.extend(
        ai_tool_call(
            "inspect_diagnosis",
            {"diagnoses": [STEMI_ID, LONG_QT_ID]},
            thought=f"Read ledger rows ({index}).",
            call_id=f"h-inspect-{index}",
        )
        for index in range(n)
    )
    calls.append(ai_stop("Would keep going."))
    return calls


def _master_build_ledger_fallback_markdown(
    *,
    case: dict[str, Any],
    ledger: dict[str, Any],
    fallback_reason: str,
) -> tuple[str, str]:
    """Master's ledger fallback (present rows have no evidence ids)."""
    rows = _ledger_rows(ledger)
    labels = _candidate_labels(case)
    math = _candidate_math_status(case)
    present_lines: list[str] = []
    open_lines: list[str] = []
    for dx_id in sorted(rows):
        row = rows.get(dx_id) or {}
        status = str(row.get("status") or STATUS_OPEN)
        label = labels.get(dx_id, dx_id)
        if status == STATUS_PRESENT:
            present_lines.append(f"- [[{dx_id}]] ({label})")
        elif status == STATUS_OPEN:
            note = str(row.get("note") or "").strip()
            extra = f"; {note}" if note else ""
            math_status = math.get(dx_id, "?")
            if math_status == MATH_STATUS_PENDING:
                missing = missing_patient_for_math(case, dx_id)
                pending = f" (missing {', '.join(missing)})" if missing else " (not decided)"
                extra = f"{pending}{extra}"
            open_lines.append(
                f"- {label} ([[{dx_id}]]): ledger open, math={math_status}{extra}"
            )
    findings = (
        "**Incomplete report (automated fallback).** "
        f"The run ended without `submit_report` ({fallback_reason}). "
        "Code assembled Findings and Conclusion from the diagnosis ledger."
    )
    conclusion_parts = [
        "**Incomplete automated conclusion.** Present ledger rows:",
    ]
    if present_lines:
        conclusion_parts.extend(present_lines)
    else:
        conclusion_parts.append("- none")
    conclusion_parts.append("")
    conclusion_parts.append("Still-open rows (math status):")
    if open_lines:
        conclusion_parts.extend(open_lines)
    else:
        conclusion_parts.append("- none")
    return findings, "\n".join(conclusion_parts)


def _present_evidence_ids(ledger: Any, diagnosis_id: str) -> list[str]:
    rows = ledger.get("rows") if isinstance(ledger, dict) else {}
    row = rows.get(diagnosis_id) if isinstance(rows, dict) else {}
    if not isinstance(row, dict):
        return []
    return [str(eid).strip() for eid in (row.get("evidence_ids") or []) if str(eid).strip()]


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_volatile(item)
            for key, item in value.items()
            if key not in {"at", "updated_at", "generated_at", "created_at"}
        }
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def _report_and_ledger(state: ReasoningRunState) -> tuple[Any, Any, str]:
    snapshot = state.read()
    report = _strip_volatile(snapshot.payload(REPORT_STORE))
    ledger = _strip_volatile(snapshot.payload(LEDGER_STORE))
    markdown = report_markdown(state) if (state.run_dir / REPORT_MD_FILENAME).is_file() else ""
    json_path = state.run_dir / REPORT_JSON_FILENAME
    if json_path.is_file():
        document = _strip_volatile(json.loads(json_path.read_text(encoding="utf-8")))
        report = {**report, "document": document}
    return report, ledger, markdown


def _paid_call_count(run_dir: Path) -> tuple[int, float]:
    usd_values = []
    for row in load_rows(run_dir):
        usd = row_cost_usd(row)
        if usd is not None and usd > 0:
            usd_values.append(float(usd))
    return len(usd_values), round(sum(usd_values), 8)


def test_reasoning_run_budget_keeps_evaluation_limit(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with job_budget(10.0, run_path=tmp_path):
        with reasoning_run_budget(run_dir) as owned:
            assert owned is False
            budget = current_budget()
            assert budget is not None
            assert budget.limit_usd == 10.0


def test_under_limit_run_is_byte_identical_to_unwrapped(tmp_path: Path):
    script = _with_cost(zero_beat_submit_script(), 0.01)

    def _run(folder: Path, *, wrap: bool) -> tuple[Any, Any, str]:
        state, _fixture = seed_zero_beat_run(folder)
        try:
            fake = ScriptedChatModel(responses=list(script))
            if wrap:
                with reasoning_run_budget(folder, limit_usd=2.0):
                    from app.evaluation_cost import bind_paid_llm

                    run_dry_v5(
                        state,
                        bind_paid_llm(fake),
                        via="package",
                        recording_id="uploaded:demo/zero_beat_039c",
                        slot_range="all",
                    )
            else:
                run_dry_v5(
                    state,
                    fake,
                    via="package",
                    recording_id="uploaded:demo/zero_beat_039c",
                    slot_range="all",
                )
            return _report_and_ledger(state)
        finally:
            discard_reasoning_run_state(state.run_dir)

    wrapped = _run(tmp_path / "wrapped", wrap=True)
    plain = _run(tmp_path / "plain", wrap=False)
    assert wrapped == plain
    report, _ledger, markdown = wrapped
    assert report_is_submitted(report) is True
    assert report.get("incomplete") is not True
    assert "cost limit" not in str(report.get("fallback_reason") or "")
    assert markdown


def test_over_limit_run_stops_with_incomplete_report_and_open_branches(reasoning_root, monkeypatch):
    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    lead = ScriptedChatModel(responses=_with_cost(_inspect_script(20), CALL_USD))
    monkeypatch.setattr("app.reasoning_service.LLM_FACTORY", lambda: lead)
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)

    body = _start_body(recording_id=BEATS_WINDOW_SIGNAL_ID)
    body["cost_limit_usd"] = 2.0
    response = client.post("/api/reasoning/runs", json=body)
    assert response.status_code == 200, response.text
    run_id = _run_id(BEATS_WINDOW_SIGNAL_ID)
    run_dir = reasoning_root.joinpath(*run_id.split("/"))
    paid_calls, paid_usd = _paid_call_count(run_dir)
    assert paid_calls <= 3
    assert paid_usd < 2.0 + CALL_USD + 1e-9
    assert lead.cursor <= 3

    status = client.get(f"/api/reasoning/runs/{run_id}")
    assert status.status_code == 200, status.text
    status_body = status.json()
    assert status_body["status"] != "failed"
    assert status_body["status"] != "error"
    assert status_body.get("stop_reason") == "cost limit reached"

    report = client.get("/api/reasoning/report", params={"path": run_id})
    assert report.status_code == 200, report.text
    report_body = report.json()
    assert report_body.get("incomplete") is True
    assert report_body.get("draft") is False
    assert report_body.get("stop_reason") == "cost limit reached"
    assert report_body.get("fallback_reason") == "cost limit reached"
    assert "error" not in (report_body.get("status") or "")

    store = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        report_store = store.read().payload(REPORT_STORE)
        ledger = store.read().payload(LEDGER_STORE)
        rows = ledger.get("rows") if isinstance(ledger, dict) else {}
        assert report_is_submitted(report_store) is False
        assert report_store.get("incomplete") is True
        assert report_store.get("fallback_reason") == "cost limit reached"
        assert str((rows.get(LONG_QT_ID) or {}).get("status") or "") == STATUS_OPEN
        markdown = report_markdown(store)
        assert "Long_QT" in markdown or "Long QT" in markdown
        conclusion = ((report_store.get("sections") or {}).get("conclusion") or {}).get("markdown") or ""
        assert "Still-open" in conclusion
        assert "Long_QT" in conclusion
        present_row = rows.get(STEMI_ID) or {}
        assert str(present_row.get("status") or "") == STATUS_PRESENT
        eids = _present_evidence_ids(ledger, STEMI_ID)
        assert eids
        for eid in eids:
            assert f"[{eid}]" in conclusion
    finally:
        discard_reasoning_run_state(store.run_dir)


def test_turn_cap_fallback_is_byte_identical_to_master(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "turn-cap", beats_window_fixture())
    try:
        snapshot = state.read()
        case = snapshot.payload(CASE_STORE)
        ledger = snapshot.payload(LEDGER_STORE)
        eids = _present_evidence_ids(ledger, STEMI_ID)
        assert str((ledger.get("rows") or {}).get(STEMI_ID, {}).get("status") or "") == STATUS_PRESENT
        assert eids
        expected_findings, expected_conclusion = _master_build_ledger_fallback_markdown(
            case=case,
            ledger=ledger,
            fallback_reason="turn cap reached",
        )
        assert "; evidence" not in expected_conclusion
        applied = apply_ledger_fallback_report_if_needed(state, stopped_reason="max_iterations")
        assert applied
        report = state.read().payload(REPORT_STORE)
        findings = ((report.get("sections") or {}).get("findings") or {}).get("markdown") or ""
        conclusion = ((report.get("sections") or {}).get("conclusion") or {}).get("markdown") or ""
        assert findings == expected_findings
        assert conclusion == expected_conclusion
        live_findings, live_conclusion = build_ledger_fallback_markdown(
            case=case,
            ledger=ledger,
            fallback_reason="turn cap reached",
        )
        assert (live_findings, live_conclusion) == (expected_findings, expected_conclusion)
        for eid in eids:
            assert f"[{eid}]" not in conclusion
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_cost_limit_fallback_includes_evidence_ids(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "cost-limit", beats_window_fixture())
    try:
        snapshot = state.read()
        case = snapshot.payload(CASE_STORE)
        ledger = snapshot.payload(LEDGER_STORE)
        eids = _present_evidence_ids(ledger, STEMI_ID)
        assert str((ledger.get("rows") or {}).get(STEMI_ID, {}).get("status") or "") == STATUS_PRESENT
        assert eids
        _master_findings, master_conclusion = _master_build_ledger_fallback_markdown(
            case=case,
            ledger=ledger,
            fallback_reason="cost limit reached",
        )
        applied = apply_ledger_fallback_report_if_needed(state, stopped_reason="cost_limit")
        assert applied
        report = state.read().payload(REPORT_STORE)
        conclusion = ((report.get("sections") or {}).get("conclusion") or {}).get("markdown") or ""
        assert report.get("fallback_reason") == "cost limit reached"
        assert conclusion != master_conclusion
        for eid in eids:
            assert f"[{eid}]" in conclusion
        assert "; evidence" in conclusion
    finally:
        discard_reasoning_run_state(state.run_dir)
