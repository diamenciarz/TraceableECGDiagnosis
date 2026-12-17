"""STA-174: case-session job, SSE stage events, math edits. No LLM."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.case_session import (
    CaseSession,
    REASONING_WAITING,
    STAGES,
    events_since,
    notify_signal_context_changed,
    session_key,
    start_case_session,
)
from app.live_session import format_sse
from reasoning.case_builder import MATH_STATUS_PENDING, MATH_STATUS_PRESENT


def _meta(_session: CaseSession) -> dict:
    return {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]}


def _evaluate(session: CaseSession) -> dict:
    if "troponin" not in session.patient_values:
        return {
            "candidates": [
                {
                    "id": "acute_myocardial_infarction",
                    "math_status": MATH_STATUS_PENDING,
                    "missing_patient": ["troponin"],
                }
            ]
        }
    return {
        "candidates": [
            {
                "id": "acute_myocardial_infarction",
                "math_status": MATH_STATUS_PRESENT,
            }
        ]
    }


def _start(tmp_path: Path, **kwargs) -> CaseSession:
    defaults = dict(
        patient_id="p1",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        evaluate_fn=_evaluate,
        patient_records={"labs": [], "meds": [], "visits": []},
        synchronous=True,
    )
    defaults.update(kwargs)
    return start_case_session(**defaults)


def test_stage_names_are_the_pipeline_order():
    assert STAGES == (
        "signal",
        "delineation",
        "mapping",
        "context",
        "math",
        "reasoning",
        "report",
    )


def test_session_key_coerces_missing_parts_to_empty_strings():
    assert session_key("p", "s", "g") == ("p", "s", "g")
    assert session_key(None, None, None) == ("", "", "")  # type: ignore[arg-type]
    assert session_key("", "sig", "kb") == ("", "sig", "kb")


def test_event_order_signal_first_mapping_concurrent_math_after_chunk(tmp_path: Path):
    first_chunk = threading.Event()
    mapping_release = threading.Event()

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 100}
        first_chunk.set()
        assert mapping_release.wait(timeout=2)
        yield {"start_sample": 100, "end_sample": 200}

    def assign_fn(_session):
        assert first_chunk.wait(timeout=2)
        mapping_release.set()
        return {"assignments": [{"node_name": "troponin", "value": 1.2}]}

    session = _start(tmp_path, delineate_fn=delineate_fn, assign_fn=assign_fn)
    events = events_since(session.id, since=0)
    assert events
    assert events[0]["stage"] == "signal"
    assert events[0]["seq"] == 1
    stages_in_order = [row["stage"] for row in events]
    assert stages_in_order.index("signal") == 0
    mapping_running = next(row for row in events if row["stage"] == "mapping" and row["state"] == "running")
    delineation_done = next(row for row in events if row["stage"] == "delineation" and row["state"] == "done")
    mapping_done = next(row for row in events if row["stage"] == "mapping" and row["state"] == "done")
    delineation_running = next(
        row for row in events if row["stage"] == "delineation" and row["state"] == "running"
    )
    assert mapping_running["seq"] < delineation_done["seq"]
    assert delineation_running["seq"] < mapping_done["seq"]
    first_math = next(row for row in events if row["stage"] == "math")
    first_chunk_event = next(
        row
        for row in events
        if row["stage"] == "delineation" and row["state"] == "running" and row.get("covered_ranges")
    )
    assert first_math["seq"] > first_chunk_event["seq"] or first_math["seq"] > delineation_running["seq"]
    math_pending = [
        row
        for row in events
        if row["stage"] == "math"
        and any(
            item.get("math_status") == MATH_STATUS_PENDING
            for item in (row.get("detail") or {}).get("candidates") or []
        )
    ]
    assert math_pending
    reasoning = next(row for row in events if row["stage"] == "reasoning")
    assert reasoning["state"] == "queued"
    assert reasoning["detail"] == REASONING_WAITING
    assert session.stages["reasoning"]["state"] == "queued"
    assert session.status == "waiting"


def test_events_resumable_with_since(tmp_path: Path):
    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
    )
    all_events = events_since(session.id, since=0)
    assert all_events[0]["seq"] == 1
    rest = events_since(session.id, since=1)
    assert rest[0]["seq"] == 2
    assert len(rest) == len(all_events) - 1
    assert format_sse(all_events[0]).startswith("data: ")
    drained = asyncio.run(_collect(session.id))
    assert drained
    assert all(item.startswith("data: ") for item in drained)


async def _collect(session_id: str) -> list[str]:
    from app.case_session import iter_case_events

    return [item async for item in iter_case_events(session_id, since=0)]


def test_edit_after_reasoning_marks_out_of_date_without_starting_a_run(tmp_path: Path):
    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
    )
    assert session.stages["reasoning"]["state"] == "queued"
    session.attach_reasoning_run(object(), run_id="existing-run")
    before_count = len(events_since(session.id, since=0))
    session.apply_patient_edit({"troponin": 1.2})
    assert session.out_of_date is True
    assert session.reasoning_run_id == "existing-run"
    assert session.stages["reasoning"]["state"] == "queued"
    after = events_since(session.id, since=before_count)
    assert any(row["stage"] == "math" for row in after)
    assert any(row["stage"] == "report" and (row.get("detail") or {}).get("out_of_date") for row in after)
    cand = (session.case or {}).get("candidates") or []
    assert cand and cand[0]["math_status"] == MATH_STATUS_PRESENT


def test_signal_context_change_marks_session_stale_without_starting_reasoning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
    )
    session.context_tabs = [
        {"id": "sig-tab", "scope": "signal_context"},
        {"id": "pat-tab", "scope": "patient_context"},
    ]
    session.attach_reasoning_run(object(), run_id="existing-run")
    calls: list[object] = []
    monkeypatch.setattr(
        "app.reasoning_service.start_click_time_reasoning_run",
        lambda **kwargs: calls.append(kwargs) or {"id": "nope"},
    )
    monkeypatch.setattr(
        CaseSession,
        "request_run",
        lambda self: calls.append("request_run") or self.public_state(),
    )
    notify_signal_context_changed(session.patient_id, session.signal_id)
    assert session.out_of_date is True
    assert session.reasoning_run_id == "existing-run"
    assert session.stages["reasoning"]["state"] == "queued"
    assert [tab["id"] for tab in session.context_tabs] == ["pat-tab"]
    assert calls == []
    notify_signal_context_changed("other", session.signal_id)
    assert [tab["id"] for tab in session.context_tabs] == ["pat-tab"]


def test_http_case_session_state_and_sse(tmp_path: Path):
    from app.main import app

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
    )
    client = TestClient(app)
    missing = client.get("/api/case-sessions/missing")
    assert missing.status_code == 404
    state = client.get(f"/api/case-sessions/{session.id}")
    assert state.status_code == 200
    body = state.json()
    assert body["id"] == session.id
    assert body["stages"]["signal"]["state"] == "done"
    assert body["stages"]["reasoning"]["state"] == "queued"
    with client.stream("GET", f"/api/case-sessions/{session.id}/events") as response:
        text = response.read().decode()
    assert text.startswith("data: ")
    assert "signal" in text
    resumed = client.get(f"/api/case-sessions/{session.id}/events", params={"since": 1})
    assert resumed.status_code == 200


def test_math_detail_includes_existing_confidence_value(tmp_path: Path):
    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    def evaluate_fn(_session):
        return {
            "candidates": [
                {
                    "id": "acute_myocardial_infarction",
                    "math_status": MATH_STATUS_PRESENT,
                    "confidence_value": "Class IIa",
                }
            ]
        }

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        evaluate_fn=evaluate_fn,
    )
    detail = session.stages["math"].get("detail") or {}
    rows = detail.get("candidates") or []
    assert rows
    assert rows[0]["confidence_value"] == "Class IIa"


def test_provisional_read_endpoint_removed_and_absent_from_public_state(tmp_path: Path):
    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
    )
    from app.main import app

    client = TestClient(app)
    missing = client.post("/api/case-sessions/missing/provisional-read", json={"diagnoses": ["STEMI"]})
    assert missing.status_code == 404
    saved = client.post(
        f"/api/case-sessions/{session.id}/provisional-read",
        json={"diagnoses": ["acute_myocardial_infarction"], "note": "note-one"},
    )
    assert saved.status_code == 404
    state = client.get(f"/api/case-sessions/{session.id}").json()
    assert "provisional_read" not in state


def test_public_state_includes_patient_context(tmp_path: Path):
    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": [{"node_name": "troponin", "value": 1.2}]},
        patient_values={"age": 64},
    )
    state = session.public_state()
    ids = {row["id"] for row in state["patient_context"]}
    assert "age" in ids
    assert "troponin" in ids


def _context_fn(calls: list[str], *, fail: bool = False, hold: threading.Event | None = None):
    def context_tabs_fn(_session, request):
        kind = str(request.get("kind") or "")
        calls.append(kind)
        if hold is not None:
            assert hold.wait(timeout=2)
        if fail:
            raise RuntimeError("context failed")
        on_tab = request["on_tab"]
        on_tab({"id": kind, "title": kind, "blocks": []})
        return {}

    return context_tabs_fn


def test_context_stage_runs_after_mapping_for_patient_then_signal(tmp_path: Path):
    calls: list[str] = []

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=_context_fn(calls),
        context_cache_root=tmp_path / "ctx-cache",
    )
    assert calls == ["patient_context", "signal_context"]
    assert session.stages["context"]["state"] == "done"
    running = [row for row in events_since(session.id, since=0) if row["stage"] == "context" and row["state"] == "running"]
    done = [row for row in events_since(session.id, since=0) if row["stage"] == "context" and row["state"] == "done"]
    assert running
    assert done
    assert running[0]["seq"] < done[0]["seq"]


def test_context_failure_does_not_block_math(tmp_path: Path):
    calls: list[str] = []

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=_context_fn(calls, fail=True),
        context_cache_root=tmp_path / "ctx-cache",
    )
    assert session.stages["math"]["state"] == "done"
    assert session.stages["context"]["state"] == "error"
    assert session.stages["context"]["detail"]["error"] == "context failed"
    assert session.status == "waiting"


def test_math_finishes_while_context_agent_still_running(tmp_path: Path):
    calls: list[str] = []
    hold = threading.Event()
    started = threading.Event()

    def context_tabs_fn(_session, request):
        kind = str(request.get("kind") or "")
        calls.append(kind)
        started.set()
        assert hold.wait(timeout=2)
        request["on_tab"]({"id": kind, "title": kind, "blocks": []})
        return {}

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=context_tabs_fn,
        context_cache_root=tmp_path / "ctx-cache",
        synchronous=False,
    )
    assert started.wait(timeout=2)
    deadline = time.time() + 2
    while time.time() < deadline and session.stages.get("math", {}).get("state") != "done":
        time.sleep(0.01)
    assert session.stages["math"]["state"] == "done"
    assert session.stages["context"]["state"] == "running"
    hold.set()
    assert session._context_done.wait(timeout=2)
    assert session.stages["context"]["state"] == "done"
    assert session.status == "waiting"


def test_provider_error_leaves_the_other_kind_and_does_not_cache(tmp_path: Path):
    from app.context_tabs_cache import clear_memory, load_into_memory
    from app.case_session import clear_case_sessions
    from ecgpipeline.llm_settings import ModelUnreachable

    calls: list[str] = []
    patient_attempts = {"n": 0}
    cache_root = tmp_path / "ctx-cache"

    def context_tabs_fn(_session, request):
        kind = str(request.get("kind") or "")
        calls.append(kind)
        if kind == "patient_context":
            patient_attempts["n"] += 1
            if patient_attempts["n"] == 1:
                raise ModelUnreachable(cause="bad_key")
            request["on_tab"]({"id": "pat", "title": "Patient", "blocks": []})
            return {"status": "finished"}
        request["on_tab"]({"id": "sig", "title": "Signal", "blocks": []})
        return {"status": "finished"}

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    clear_memory()
    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=context_tabs_fn,
        context_cache_root=cache_root,
    )
    assert session.stages["context"]["state"] == "error"
    assert "API key" in str(session.stages["context"]["detail"].get("error") or "")
    assert session.model_unreachable is True
    assert session.public_state()["model_unreachable"] is True
    notice = session.public_state()["model_unreachable_notice"]
    assert notice["cause"] == "bad_key"
    assert notice["user_fixable"] is True
    assert "API key" in notice["message"]
    assert any(tab.get("id") == "sig" for tab in session.context_tabs)
    store = load_into_memory("p1", cache_root)
    kinds = [
        str(row.get("kind") or "")
        for row in (store.get("entries") or {}).values()
        if isinstance(row, dict)
    ]
    assert "signal_context" in kinds
    assert "patient_context" not in kinds

    calls.clear()
    clear_case_sessions()
    retry = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=context_tabs_fn,
        context_cache_root=cache_root,
    )
    assert "patient_context" in calls
    assert patient_attempts["n"] == 2
    assert retry.stages["context"]["state"] == "done"
    assert {tab.get("id") for tab in retry.context_tabs} >= {"sig", "pat"}


def test_worker_error_status_writes_no_cache_entry(tmp_path: Path, caplog):
    import logging

    from app.context_tabs_cache import clear_memory, load_into_memory

    cache_root = tmp_path / "ctx-cache"

    def context_tabs_fn(_session, request):
        return {"tabs": [], "status": "error", "error": "worker down"}

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    clear_memory()
    with caplog.at_level(logging.ERROR):
        session = _start(
            tmp_path,
            delineate_fn=delineate_fn,
            assign_fn=lambda _s: {"assignments": []},
            context_tabs_fn=context_tabs_fn,
            context_cache_root=cache_root,
        )
    store = load_into_memory("p1", cache_root)
    assert store.get("entries") in ({}, None) or store.get("entries") == {}
    assert session.stages["context"]["state"] == "error"
    assert session.stages["context"]["detail"]["error"] == "worker down"
    assert "worker down" in caplog.text
    assert "status=error" in caplog.text or "failed" in caplog.text


def _forbid_assignment_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("assignment model should not be called")

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", boom)


def test_session_without_mapping_cache_does_not_call_assignment_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("assign_patient_nodes should not be called")

    _forbid_assignment_model(monkeypatch)
    monkeypatch.setattr("app.patient_assignment.assign_patient_nodes", boom)

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=None,
    )
    assert session.stages["mapping"]["state"] == "done"


def test_posted_patient_values_do_not_call_assignment_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _forbid_assignment_model(monkeypatch)

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=None,
        patient_values={"age": 64},
    )
    assert session.stages["mapping"]["state"] == "done"
    assert session.patient_values["age"] == 64


def test_accepted_cache_skips_assignment_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.patient_assignment_cache import save_assignment_cache

    monkeypatch.setattr("app.patient_assignment_cache.CACHE_DIR", tmp_path / "assign-cache")
    save_assignment_cache(
        "tiny.graphml",
        "p1",
        "uploaded:demo/case",
        [{
            "node_name": "age",
            "subject_key": "age",
            "datatype": "number",
            "value": 71,
            "quotes": [],
            "spans": [],
            "status": "found",
        }],
        records={"labs": [], "meds": [], "visits": []},
        flagged=[],
    )
    saved = next((tmp_path / "assign-cache").rglob("*.json"))
    body = json.loads(saved.read_text(encoding="utf-8"))
    body["mapping_complete"] = True
    saved.write_text(json.dumps(body), encoding="utf-8")

    _forbid_assignment_model(monkeypatch)

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=None,
    )
    assert session.stages["mapping"]["state"] == "done"
    assert session.patient_values.get("age") == 71


def test_missing_context_line_on_all_not_found(tmp_path: Path):
    from app.patient_context_mapping import MISSING_CONTEXT_LINE
    from reasoning.context_tabs import build_context_tab_page

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {
            "assignments": [
                {"node_name": "age", "value": None, "status": "not_found"},
            ]
        },
        context_tabs_fn=lambda _s, request: {"status": "finished"},
    )
    assert session.patient_context_missing is True
    assert session.public_state()["patient_context_missing"] is True
    page = build_context_tab_page(
        "index",
        tabs=session.context_tabs,
        missing_context=True,
        mapping=[{"node_name": "age", "value": None, "quotes": []}],
    )
    texts = [str(block.get("text") or "") for block in page.get("blocks") or []]
    assert MISSING_CONTEXT_LINE in texts
    table = next(block for block in page.get("blocks") or [] if block.get("kind") == "table")
    assert table["rows"][0]["node"] == "age"


def test_context_error_line_and_mapping_list_when_tabs_fail(tmp_path: Path):
    from reasoning.context_tabs import NO_EXTRA_TABS_LINE, build_context_tab_page

    mapping = [{"node_name": "age", "value": 64, "quotes": ["Age 64 years"]}]

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": mapping},
        context_tabs_fn=lambda _s, request: {"tabs": [], "status": "error", "error": "provider overloaded"},
        context_cache_root=tmp_path / "ctx-cache",
    )
    assert session.stages["context"]["state"] == "error"
    assert session.stages["context"]["detail"]["error"] == "provider overloaded"
    page = build_context_tab_page(
        "index",
        tabs=session.context_tabs,
        mapping=mapping,
        unavailable=True,
        context_error=str(session.stages["context"]["detail"]["error"]),
    )
    assert page["blocks"]
    assert page["blocks"][0]["kind"] == "table"
    assert page["blocks"][0]["rows"][0]["value"] == 64
    assert page["blocks"][0]["rows"][0]["quote"] == "Age 64 years"
    texts = [str(block.get("text") or "") for block in page["blocks"] if block.get("kind") == "text"]
    assert "provider overloaded" in texts
    assert NO_EXTRA_TABS_LINE not in texts


def test_zero_generated_tabs_line_keeps_mapping(tmp_path: Path):
    from reasoning.context_tabs import NO_EXTRA_TABS_LINE, build_context_tab_page

    mapping = [{"node_name": "potassium", "value": "3.8", "quotes": ["K 3.8"]}]
    page = build_context_tab_page(
        "index",
        tabs=[],
        mapping=mapping,
        unavailable=False,
    )
    assert page["blocks"][0]["kind"] == "table"
    assert page["blocks"][0]["rows"][0]["node"] == "potassium"
    texts = [str(block.get("text") or "") for block in page["blocks"] if block.get("kind") == "text"]
    assert NO_EXTRA_TABS_LINE in texts


def test_format_context_error_line_uses_notice_and_marker():
    from app.case_session import format_context_error_line

    assert format_context_error_line("boom") == "boom"
    assert format_context_error_line(
        "ignored",
        {"message": "OpenRouter API key is missing.", "user_fixable": True, "wait": False},
    ) == "OpenRouter API key is missing. You can fix this"
    assert format_context_error_line(
        "",
        {"message": "Provider is down.", "user_fixable": False, "wait": True},
    ) == "Provider is down. Just wait"


def test_generated_tabs_listed_below_mapping():
    from reasoning.context_tabs import build_context_tab_page

    page = build_context_tab_page(
        "index",
        mapping=[{"node_name": "age", "value": 64, "quotes": ["Age 64"]}],
        tabs=[{
            "id": "potassium_history",
            "title": "Potassium history",
            "scope": "patient_context",
            "blocks": [],
        }],
    )
    kinds = [block.get("kind") for block in page["blocks"]]
    assert kinds[0] == "table"
    assert kinds[-1] == "links"
    items = page["blocks"][-1]["items"]
    assert items[0]["id"] == "potassium_history"


def test_accept_again_reruns_errored_context(tmp_path: Path):
    from app.case_session import clear_case_sessions

    attempts = {"n": 0}

    def context_tabs_fn(_session, request):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return {"tabs": [], "status": "error", "error": "first pass failed"}
        request["on_tab"]({"id": request["kind"], "title": request["kind"], "blocks": []})
        return {"status": "finished"}

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    first = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": [{"node_name": "age", "value": 64}]},
        context_tabs_fn=context_tabs_fn,
        context_cache_root=tmp_path / "ctx-cache",
    )
    assert first.stages["context"]["state"] == "error"
    second = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": [{"node_name": "age", "value": 64}]},
        context_tabs_fn=context_tabs_fn,
        context_cache_root=tmp_path / "ctx-cache",
    )
    assert second is not first
    assert second.stages["context"]["state"] == "done"
    assert attempts["n"] > 1
    clear_case_sessions()


def _json_blob(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def test_mapping_run_events_omit_patient_text(tmp_path: Path):
    token_value = "ZXQ_PATIENT_TOKEN"
    token_quote = "ZXQ_QUOTE_TOKEN"

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(
        tmp_path,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {
            "assignments": [
                {
                    "node_name": "symptom",
                    "value": token_value,
                    "quotes": [token_quote],
                }
            ]
        },
        context_tabs_fn=lambda _s, request: {"tabs": [], "status": "finished"},
    )
    blob = _json_blob(events_since(session.id, since=0))
    assert token_value not in blob
    assert token_quote not in blob
    mapping_done = next(row for row in events_since(session.id, since=0) if row["stage"] == "mapping" and row["state"] == "done")
    assert mapping_done["detail"]["field_count"] == 1
    assert mapping_done["detail"]["assigned"] is True
    assert "fields" not in mapping_done["detail"]
    assert session.public_state()["patient_context"][0]["value"] == token_value
