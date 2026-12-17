"""STA-370: V7 workers that raise, hang, or are cancelled reach done."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agent_harness.worker_pool import notify_first_request_started
from ecgpipeline.llm_settings import ModelUnreachable
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, run_dry_v5
from reasoning.lead_tools import make_worker_lead_tools
from reasoning.run_state import discard_reasoning_run_state
from reasoning.turn_loop import load_package_config
from reasoning.worker_lifecycle import (
    LEAD_STATE_CANCELLED,
    LEAD_STATE_ERROR,
    LEAD_STATE_TIMED_OUT,
    cancel_worker,
    lead_state,
)
from reasoning.worker_log import load_worker_index
from reasoning.workers import run_open_workers
from tests.reasoning.test_sta360_wait_for_workers import (
    _DX,
    _last_wait_payload,
    _seed_three,
)


def _v7_config(**overrides) -> dict:
    config = load_package_config("V8")
    config.update(overrides)
    return config


def _raising_factory():
    def factory(item: str):
        class Boom(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                notify_first_request_started()
                raise RuntimeError(f"boom {item}")

        return Boom(responses=[AIMessage(content="unused")])

    return factory


def _hanging_factory(release: threading.Event):
    def factory(item: str):
        class Hang(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                notify_first_request_started()
                release.wait(timeout=60)
                return super()._generate(
                    messages, stop=stop, run_manager=run_manager, **kwargs
                )

        return Hang(responses=[ai_stop("still hanging")])

    return factory


def _unreachable_factory():
    def factory(item: str):
        class Down(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                notify_first_request_started()
                raise ModelUnreachable("provider down")

        return Down(responses=[AIMessage(content="unused")])

    return factory


class ReportLead(ScriptedChatModel):
    """Wait until workers settle, then take the submit_report path."""

    wait_payloads: list[dict] = Field(default_factory=list)
    submitted: bool = False
    lead_calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        del stop, kwargs, run_manager
        self.captured_messages.append(list(messages))
        self.lead_calls += 1
        last = _last_wait_payload(messages)
        last_name = _last_tool_name(messages)
        if last is not None:
            self.wait_payloads.append(last)
        if last_name == "submit_report":
            message: AIMessage = ai_stop("Report submitted.")
        elif last and (
            last.get("done") or last.get("start_error")
        ):
            self.submitted = True
            message = ai_tool_call("submit_report", {}, call_id=f"submit-{self.lead_calls}")
        else:
            message = ai_tool_call(
                "wait_for_workers",
                {},
                call_id=f"wait-{self.lead_calls}",
            )
        token_usage = {"prompt_tokens": 24, "completion_tokens": 8, "cost": 0}
        message = message.model_copy(
            update={"response_metadata": {"token_usage": token_usage}}
        )
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": token_usage},
        )


def _last_tool_name(messages) -> str:
    for item in reversed(list(messages)):
        name = str(getattr(item, "name", "") or "")
        if name:
            return name
    return ""


def _tree_states(run_dir: Path) -> dict[str, str]:
    index = load_worker_index(run_dir)
    found: dict[str, str] = {}
    for row in index.get("workers") or []:
        if not isinstance(row, dict):
            continue
        diagnosis = str(row.get("diagnosis") or "")
        if diagnosis in _DX:
            found[diagnosis] = lead_state(str(row.get("state") or ""))
    return found


def _patch_open_workers(monkeypatch, factory) -> None:
    real = run_open_workers

    def patched(state_arg, *, llm, **kwargs):
        del llm
        return real(state_arg, llm=factory, **kwargs)

    monkeypatch.setattr("reasoning.lead_tools.run_open_workers", patched)


def _run_lead(tmp_path: Path, monkeypatch, factory, **config_overrides) -> ReportLead:
    state, graph = _seed_three(tmp_path)
    lead = ReportLead(responses=[AIMessage(content="unused")])
    config = _v7_config(**config_overrides)
    _patch_open_workers(monkeypatch, factory)
    try:
        run_dry_v5(
            state,
            lead,
            via="execute",
            agent_name="V8",
            config=config,
            graph=graph,
            recording_id="uploaded:demo/sta370",
        )
        return lead, state
    except Exception:
        discard_reasoning_run_state(state.run_dir)
        raise


def test_raising_worker_is_done_and_lead_submits(tmp_path: Path, monkeypatch):
    lead, state = _run_lead(tmp_path / "raise", monkeypatch, _raising_factory())
    try:
        states = _tree_states(state.run_dir)
        assert states
        assert all(value == LEAD_STATE_ERROR for value in states.values())
        assert any(payload.get("done") for payload in lead.wait_payloads)
        assert lead.submitted is True
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_hanging_worker_times_out_and_lead_submits(tmp_path: Path, monkeypatch):
    release = threading.Event()
    lead = None
    state = None
    try:
        lead, state = _run_lead(
            tmp_path / "hang",
            monkeypatch,
            _hanging_factory(release),
            worker_wall_clock_timeout_s=0.4,
        )
        states = _tree_states(state.run_dir)
        assert states
        assert all(value == LEAD_STATE_TIMED_OUT for value in states.values())
        assert any(
            payload.get("done")
            or any(str(row.get("state") or "") == LEAD_STATE_TIMED_OUT for row in payload.get("workers") or [])
            for payload in lead.wait_payloads
        )
        assert lead.submitted is True
    finally:
        release.set()
        if state is not None:
            discard_reasoning_run_state(state.run_dir)


def test_cancelled_worker_is_done_and_lead_submits(tmp_path: Path, monkeypatch):
    release = threading.Event()
    state, graph = _seed_three(tmp_path / "cancel")
    lead = ReportLead(responses=[AIMessage(content="unused")])
    config = _v7_config(worker_wall_clock_timeout_s=60)
    _patch_open_workers(monkeypatch, _hanging_factory(release))
    stop_cancel = threading.Event()

    def _cancel_when_running() -> None:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not stop_cancel.is_set():
            tree = [
                row
                for row in (load_worker_index(state.run_dir).get("workers") or [])
                if isinstance(row, dict) and str(row.get("diagnosis") or "") in _DX
            ]
            running = [
                str(row.get("id") or "")
                for row in tree
                if lead_state(str(row.get("state") or "")) == "running"
            ]
            for worker_id in running:
                cancel_worker(state.run_dir, worker_id)
            if tree and len(tree) >= len(_DX) and not running:
                return
            time.sleep(0.02)

    cancel_thread = threading.Thread(target=_cancel_when_running, daemon=True)
    cancel_thread.start()
    try:
        run_dry_v5(
            state,
            lead,
            via="execute",
            agent_name="V8",
            config=config,
            graph=graph,
            recording_id="uploaded:demo/sta370",
        )
        states = _tree_states(state.run_dir)
        assert states
        assert all(value == LEAD_STATE_CANCELLED for value in states.values())
        assert any(payload.get("done") for payload in lead.wait_payloads)
        assert lead.submitted is True
    finally:
        stop_cancel.set()
        release.set()
        cancel_thread.join(timeout=2)
        discard_reasoning_run_state(state.run_dir)


def test_unreachable_wave_marks_every_worker_done(tmp_path: Path):
    state, graph = _seed_three(tmp_path / "unreachable")
    config = _v7_config()
    try:
        with pytest.raises(ModelUnreachable):
            run_open_workers(
                state,
                llm=_unreachable_factory(),
                graph=graph,
                agent_name="V8",
                config=config,
            )
        states = _tree_states(state.run_dir)
        assert set(states) == set(_DX)
        assert all(value == LEAD_STATE_ERROR for value in states.values())
        assert all(value != "running" for value in states.values())
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v7_config_names_the_stall_settings():
    config = load_package_config("V8")
    assert "worker_wall_clock_timeout_s" in config
    assert float(config["worker_wall_clock_timeout_s"]) > 0
    assert "worker_no_progress_limit" not in config


def test_wait_for_workers_doc_mentions_timeout_and_deadline(tmp_path: Path):
    from reasoning.harness import seed_zero_beat_run

    state, _fixture = seed_zero_beat_run(tmp_path / "sta370-docs")
    try:
        tools = {
            item.name: item
            for item in make_worker_lead_tools(
                state,
                agent_name="V8",
                config=load_package_config("V8"),
            )
        }
        wait_doc = tools["wait_for_workers"].description or ""
        assert "timed_out" in wait_doc
        assert "wall-clock limit" in wait_doc
        assert "timeout_s" not in wait_doc
    finally:
        discard_reasoning_run_state(state.run_dir)
