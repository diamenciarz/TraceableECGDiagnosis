"""Reasoning V6: STA-260–264 fixes, with V5 keeping today's behaviour."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from ecgpipeline.llm_settings import CAUSE_NO_INTERNET, ModelUnreachable
from graph_building.context_editing import STATE_MESSAGE_ID, reset_trigger_tokens
from graph_building.control import RunStopped, request_stop
from tests.helpers.step_fixtures import write_cost_rows
from reasoning.context_editing import (
    REASONING_TASK_ID,
    ReasoningContextEditingMiddleware,
    latest_reasoning_handoff,
)
from reasoning.harness import (
    LONG_QT_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    run_dry_v5,
    seed_zero_beat_run,
)
from reasoning.lead_worker import STATUS_ERROR, STATUS_FINISHED, LeadWorker, WorkerKind, WorkerOutcome
from reasoning.run_state import LEDGER_STORE, discard_reasoning_run_state
from reasoning.turn_loop import (
    config_flag,
    load_package_config,
    load_model_unreachable_notice,
    package_dir,
    reasoning_parallel_workers,
)
from reasoning.workers import run_open_workers
from tests.graph_building.test_context_editing import _apply
from tests.reasoning.test_reasoning_model_unreachable import _assert_api_notice_shape
from tests.reasoning.test_reasoning_workers import RHYTHM_ID, _seed_linked


def _six_tool_script() -> list:
    return [
        ai_tool_call(
            "inspect_diagnosis",
            {"diagnoses": [LONG_QT_ID]},
            thought=f"inspect {index}",
            call_id=f"cap-{index}",
        )
        for index in range(6)
    ] + [ai_stop("Done.")]


def _v6_config(**overrides) -> dict:
    cfg = load_package_config("V8")
    cfg.update(overrides)
    return cfg


def _write_cost_rows(run_dir: Path, rows: list[dict]) -> None:
    """A reasoning run's money rows are ``model_call`` step records (no per-run ``cost.jsonl``)."""
    write_cost_rows(run_dir, rows)


def _unreachable() -> ModelUnreachable:
    return ModelUnreachable(cause=CAUSE_NO_INTERNET)


def _fake_kind() -> WorkerKind:
    def make_tools(_state, holder, **_):
        @tool("finish")
        def finish(note: str) -> str:
            """Finish this fake worker with a note."""
            holder["kind"] = "result"
            holder["payload"] = {"note": note}
            return note

        return [finish]

    def parse(holder, *, item, worker_id, wave, worker, **_):
        del wave, worker
        if holder.get("kind") != "result":
            return None
        note = str((holder.get("payload") or {}).get("note") or "")
        return WorkerOutcome(
            diagnosis=str(item),
            worker_id=worker_id,
            status=STATUS_FINISHED,
            argument=note,
        )

    return WorkerKind(
        name="fake",
        prompt_file="worker",
        skill_names=(),
        role="worker",
        system_id="fake-system",
        make_tools=make_tools,
        own_message=lambda _state, item, **_: HumanMessage(content=f"item={item}", id="fake-own"),
        build_prefix=lambda _state, **_: [
            SystemMessage(content="You are a fake worker.", id="fake-system"),
            HumanMessage(content="shared", id="fake-case"),
        ],
        parse_outcome=parse,
        started_payload=lambda item, **_: {"diagnosis": str(item)},
        worker_id_for=lambda item: f"fake:{item}",
        no_result_error="fake returned no result",
    )


# --- STA-260: enforce max_iterations on the lead only ---

# --- STA-261: checkpoint stop at the next turn boundary ---


def test_v6_checkpoint_stop_before_turn_three(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v6-ckpt")
    try:
        run_dir = state.run_dir

        class StopAfterTwo(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                if self.cursor == 2:
                    request_stop(run_dir, mode="checkpoint")
                return result

        fake = StopAfterTwo(responses=_six_tool_script())
        result = run_dry_v5(
            state,
            fake,
            via="loop",
            agent_name="V8",
            config=_v6_config(),
            recording_id="uploaded:demo/zero_beat_039c",
        )
        assert fake.cursor <= 3
        assert fake.cursor >= 2
        assert result.stopped_reason == "should_stop"
    finally:
        discard_reasoning_run_state(state.run_dir)

def test_v6_immediate_stop_still_raises_run_stopped(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v6-imm")
    try:
        request_stop(state.run_dir, mode="immediate")
        fake = ScriptedChatModel(responses=_six_tool_script())
        with pytest.raises(RunStopped):
            run_dry_v5(
                state,
                fake,
                via="loop",
                agent_name="V8",
                config=_v6_config(),
                recording_id="uploaded:demo/zero_beat_039c",
            )
    finally:
        discard_reasoning_run_state(state.run_dir)

# --- STA-262: Max context slider ---


def _middleware(state, agent_name: str, *, prefs: Path | None = None, context_length: int = 1_000_000):
    cfg = load_package_config(agent_name)
    cfg["context_length"] = context_length
    if prefs is not None:
        cfg["context_cap_path"] = prefs
    return ReasoningContextEditingMiddleware(
        state,
        package_dir=package_dir(agent_name),
        config=cfg,
    )


def test_v6_window_numbers_honor_reasoning_slider(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v6-window")
    try:
        prefs = tmp_path / "ui_preferences.json"
        prefs.write_text(json.dumps({"reasoning_context_tokens": 262_144}), encoding="utf-8")
        _write_cost_rows(
            state.run_dir,
            [{"prompt_tokens": 1000, "context_length": 1_000_000, "role": "lead"}],
        )
        middleware = _middleware(state, "V8", prefs=prefs)
        prompt, window, capped = middleware._window_numbers()
        assert prompt == 1000
        assert window == 262_144
        assert capped is True
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v6_builder_and_reasoning_sliders_are_independent(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v6-keys")
    try:
        prefs = tmp_path / "ui_preferences.json"
        prefs.write_text(
            json.dumps({"builder_context_tokens": 524_288, "reasoning_context_tokens": 262_144}),
            encoding="utf-8",
        )
        _write_cost_rows(
            state.run_dir,
            [{"prompt_tokens": 50_000, "context_length": 1_000_000, "role": "lead"}],
        )
        v6 = _middleware(state, "V8", prefs=prefs)
        _prompt, window, capped = v6._window_numbers()
        assert window == 262_144
        assert capped is True

        prefs.write_text(json.dumps({"builder_context_tokens": 524_288}), encoding="utf-8")
        v6_builder_only = _middleware(state, "V8", prefs=prefs)
        _prompt, window, capped = v6_builder_only._window_numbers()
        assert window == 1_000_000
        assert capped is False

        from graph_building.context_offload import ContextOffloadMiddleware

        builder = ContextOffloadMiddleware(
            state.run_dir,
            context_length=1_000_000,
            context_cap_path=prefs,
        )
        prefs.write_text(
            json.dumps({"builder_context_tokens": 524_288, "reasoning_context_tokens": 262_144}),
            encoding="utf-8",
        )
        _prompt, window, capped = builder._window_numbers()
        assert window == 524_288
        assert capped is True
    finally:
        discard_reasoning_run_state(state.run_dir)

def test_v6_capped_window_triggers_code_written_handoff(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v6-handoff")
    try:
        prefs = tmp_path / "ui_preferences.json"
        prefs.write_text(json.dumps({"reasoning_context_tokens": 262_144}), encoding="utf-8")
        over_reset = reset_trigger_tokens(262_144)
        assert over_reset is not None
        _write_cost_rows(
            state.run_dir,
            [{"prompt_tokens": over_reset, "context_length": 1_000_000, "role": "lead"}],
        )
        middleware = _middleware(state, "V8", prefs=prefs)
        original = [
            SystemMessage(content="SYSTEM", id="reasoning-system"),
            HumanMessage(content="TASK", id=REASONING_TASK_ID),
        ]
        _apply(middleware.before_model({"messages": original}), original)
        ledger = state.read().payload(LEDGER_STORE)
        note = latest_reasoning_handoff(ledger)
        assert note is not None
        assert note.get("source") == "ledger"
    finally:
        discard_reasoning_run_state(state.run_dir)

# --- STA-263: worker ModelUnreachable aborts the V6 run ---


def test_v6_run_open_workers_raises_model_unreachable(tmp_path: Path):
    state, graph = _seed_linked(tmp_path / "v6-unreach")
    try:
        def factory(_diagnosis: str):
            raise _unreachable()

        with pytest.raises(ModelUnreachable):
            run_open_workers(
                state,
                llm=factory,
                graph=graph,
                recording_id="uploaded:demo/workers",
                graph_label="graph",
                slot_range="all",
                agent_name="V8",
                config=_v6_config(),
            )
        notice = load_model_unreachable_notice(state.run_dir)
        assert notice is not None
        _assert_api_notice_shape(notice)
    finally:
        discard_reasoning_run_state(state.run_dir)

def test_v6_worker_status_fan_out_aborts_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state, fixture = seed_zero_beat_run(tmp_path / "v6-fanout")
    try:
        def boom(*_args, **_kwargs):
            raise _unreachable()

        monkeypatch.setattr("reasoning.lead_tools.run_open_workers", boom)
        fake = ScriptedChatModel(
            responses=[
                ai_tool_call("worker_status", {}, thought="Start workers.", call_id="ws-1"),
                ai_stop("Stopped."),
            ]
        )
        with pytest.raises(ModelUnreachable):
            run_dry_v5(
                state,
                fake,
                via="loop",
                agent_name="V8",
                config=_v6_config(),
                graph=fixture.graph,
                recording_id="uploaded:demo/zero_beat_039c",
            )
        notice = load_model_unreachable_notice(state.run_dir)
        assert notice is not None
        _assert_api_notice_shape(notice)
    finally:
        discard_reasoning_run_state(state.run_dir)

def test_v6_runtime_error_in_one_worker_is_still_an_error_outcome(tmp_path: Path):
    state, graph = _seed_linked(tmp_path / "v6-runtime")
    try:
        class BoomModel(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                raise RuntimeError("worker boom")

        def factory(diagnosis: str):
            if diagnosis == RHYTHM_ID:
                return BoomModel(responses=[])
            return ScriptedChatModel(
                responses=[
                    ai_tool_call(
                        "return_result",
                        {
                            "verdict": "undetermined",
                            "reasoning": f"{diagnosis} stays open.",
                            "concerns": [],
                            "report_snippet": f"{diagnosis} cannot be settled.",
                        },
                        call_id=f"ret-{diagnosis}",
                    ),
                    ai_stop("Returned."),
                ]
            )

        results = run_open_workers(
            state,
            llm=factory,
            graph=graph,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
            agent_name="V8",
            config=_v6_config(),
        )
        by_id = {item.diagnosis: item for item in results}
        assert by_id[RHYTHM_ID].status == STATUS_ERROR
        assert by_id[RHYTHM_ID].error
        finished = [item for item in results if item.status == STATUS_FINISHED]
        assert finished
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- STA-264: worker pool / wave cap ---


def test_v8_config_uses_worker_pool_not_max_parallel_workers():
    cfg = load_package_config("V8")
    assert "max_parallel_workers" not in cfg
    assert reasoning_parallel_workers(cfg) is None
    assert cfg["worker_pool"]["start_width"] == 4
    assert cfg["worker_pool"]["max_width"] == 16
    assert config_flag(cfg, "checkpoint_stop_at_turn")
    assert config_flag(cfg, "honor_operator_context_cap")
    assert config_flag(cfg, "worker_error_policy")
    assert config_flag(cfg, "neutral_case_id")
    assert "abort_on_worker_unreachable" not in cfg


def test_v6_wave_obeys_parallel_cap_and_keeps_item_order(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v6-parallel")
    try:
        stats = {"current": 0, "peak": 0}
        lock = threading.Lock()

        class SlowModel(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                with lock:
                    stats["current"] += 1
                    stats["peak"] = max(stats["peak"], stats["current"])
                try:
                    time.sleep(0.12)
                    return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                finally:
                    with lock:
                        stats["current"] -= 1

        def factory(item: str):
            return SlowModel(
                responses=[
                    ai_tool_call("finish", {"note": str(item)}, call_id=f"fin-{item}"),
                    ai_stop("done"),
                ]
            )

        items = ["a", "b", "c", "d", "e"]
        worker = LeadWorker(
            state,
            _fake_kind(),
            factory,
            model_name="scripted-fake",
            agent_name="V8",
            config=_v6_config(max_parallel_workers=2),
        )
        results = worker.run_wave(items, wave=0)
        assert [item.diagnosis for item in results] == items
        assert all(item.status == STATUS_FINISHED for item in results)
        assert stats["peak"] <= 2
        assert stats["peak"] >= 1
    finally:
        discard_reasoning_run_state(state.run_dir)

