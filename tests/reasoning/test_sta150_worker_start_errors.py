"""STA-150: worker ref wording and surfaced worker start failures."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

import reasoning.lead_tools as lead_tools_module
import reasoning.worker_wait as worker_wait
from reasoning.harness import ScriptedChatModel, ai_stop
from reasoning.lead_tools import make_worker_lead_tools, worker_status
from reasoning.run_state import CASE_STORE, discard_reasoning_run_state
from reasoning.worker_log import START_ERROR_WORKER_ID, load_worker_events
from reasoning.workers import make_worker_tools
from tests.reasoning.test_lead_tools import _loads, _tools
from tests.reasoning.test_reasoning_workers import _returning_model, _seed_linked


def test_return_result_description_has_no_quote_mention(tmp_path: Path):
    state, _graph = _seed_linked(tmp_path)
    try:
        return_tool = next(
            tool for tool in make_worker_tools(state, {}) if getattr(tool, "name", "") == "return_result"
        )
        description = return_tool.description or ""
        assert "quote" not in description.lower()
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_start_error_survives_stale_delta_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Regression: stale compact delta must not hide a fan-out start_error (STA-393)."""
    state, graph = _seed_linked(tmp_path)
    release = threading.Event()
    recorded = threading.Event()
    real_delta = worker_wait.compact_worker_delta
    try:

        def _boom(*args, **kwargs):
            release.wait(10)
            raise RuntimeError("worker fan-out failed")

        real_record = lead_tools_module._record_start_error

        def _record(run_dir, message):
            real_record(run_dir, message)
            recorded.set()

        def _stale_delta(*args, **kwargs):
            payload = real_delta(*args, **kwargs)
            release.set()
            recorded.wait(10)
            for thread in threading.enumerate():
                if thread.name.startswith("v7-worker-fanout-"):
                    thread.join(10)
            return payload

        monkeypatch.setattr(lead_tools_module, "run_open_workers", _boom)
        monkeypatch.setattr(lead_tools_module, "_record_start_error", _record)
        monkeypatch.setattr(worker_wait, "compact_worker_delta", _stale_delta)
        tools = _tools(state, llm=_returning_model("unused"), graph=graph)
        payload = _loads(tools["worker_status"].invoke({}))
        assert payload.get("start_error") == "RuntimeError: worker fan-out failed", payload
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_worker_status_reports_run_open_workers_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state, graph = _seed_linked(tmp_path)
    try:

        def _boom(*args, **kwargs):
            raise RuntimeError("worker fan-out failed")

        monkeypatch.setattr(lead_tools_module, "run_open_workers", _boom)
        tools = _tools(state, llm=_returning_model("unused"), graph=graph)
        payload = _loads(tools["worker_status"].invoke({}))
        assert payload["workers"] == []
        assert payload["start_error"] == "RuntimeError: worker fan-out failed"
        events = load_worker_events(state.run_dir, START_ERROR_WORKER_ID)
        assert [row["kind"] for row in events] == ["start_error"]
        assert events[0]["message"] == "RuntimeError: worker fan-out failed"

        again = _loads(tools["worker_status"].invoke({}))
        assert again["start_error"] == payload["start_error"]
        assert again["workers"] == []
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_worker_status_reports_missing_graph_path(tmp_path: Path):
    state, _graph = _seed_linked(tmp_path)
    missing = tmp_path / "missing.graphml"
    try:
        with state.write() as tx:
            case = dict(state.read().payload(CASE_STORE))
            case["graph_path"] = str(missing)
            tx.replace(CASE_STORE, case)

        tools = _tools(
            state,
            llm=ScriptedChatModel(responses=[ai_stop("idle")]),
            graph=None,
        )
        payload = _loads(tools["worker_status"].invoke({}))
        assert payload["workers"] == []
        assert payload["start_error"] == f"GraphNotFound: missing graph file {missing}"
        events = load_worker_events(state.run_dir, START_ERROR_WORKER_ID)
        assert events[-1]["kind"] == "start_error"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_worker_status_helper_includes_start_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state, graph = _seed_linked(tmp_path)
    try:

        def _fail(*args, **kwargs):
            raise ValueError("nope")

        monkeypatch.setattr(lead_tools_module, "run_open_workers", _fail)
        ctx_tools = make_worker_lead_tools(state, llm=_returning_model("unused"), graph=graph)
        worker_status_tool = next(item for item in ctx_tools if item.name == "worker_status")
        assert "start_error" in (worker_status_tool.description or "")
        worker_status_tool.invoke({})
        raw = worker_status(state)
        payload = _loads(raw)
        assert payload["start_error"] == "ValueError: nope"
    finally:
        discard_reasoning_run_state(state.run_dir)
