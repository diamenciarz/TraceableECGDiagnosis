"""STA-312: V7 has no lead turn cap; stop modes are end_of_turn and immediate."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from graph_building.control import (
    RunStopped,
    is_cooperative_stop,
    parse_stop_mode,
    request_stop,
    stop_mode,
)
from graph_building.cost import CostLimitReached, EvaluationCostHook, evaluation_cost_hook
from graph_building.paths import MESSAGES_FILENAME
from reasoning.harness import (
    LONG_QT_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    report_markdown,
    run_dry_v5,
    seed_zero_beat_run,
)
from reasoning.report_fallback import apply_ledger_fallback_report_if_needed
from reasoning.run_state import REPORT_STORE, discard_reasoning_run_state
from reasoning.turn_loop import config_flag, load_package_config


def _inspect_script(n: int) -> list:
    calls = [
        ai_tool_call(
            "inspect_diagnosis",
            {"diagnoses": [LONG_QT_ID]},
            thought=f"inspect {index}",
            call_id=f"sta312-{index}",
        )
        for index in range(n)
    ]
    calls.append(ai_stop("Would keep going."))
    return calls


def _v7_config(**overrides) -> dict:
    cfg = load_package_config("V8")
    cfg.update(overrides)
    return cfg


def _v6_config(**overrides) -> dict:
    cfg = load_package_config("V8")
    cfg.update(overrides)
    return cfg


def test_v8_config_has_no_turn_cap():
    cfg = load_package_config("V8")
    assert "max_iterations" not in cfg
    assert "enforce_lead_turn_cap" not in cfg
    assert not config_flag(cfg, "enforce_lead_turn_cap")
    assert config_flag(cfg, "checkpoint_stop_at_turn")


def test_parse_stop_mode_maps_legacy_checkpoint():
    assert parse_stop_mode("immediate") == "immediate"
    assert parse_stop_mode("end_of_turn") == "end_of_turn"
    assert parse_stop_mode("checkpoint") == "checkpoint"
    assert parse_stop_mode(None) == "checkpoint"
    assert parse_stop_mode("CHECKPOINT") == "checkpoint"
    assert is_cooperative_stop("checkpoint")
    assert is_cooperative_stop("end_of_turn")
    assert not is_cooperative_stop("immediate")


def test_old_checkpoint_stop_file_still_reads(tmp_path: Path):
    request_stop(tmp_path, mode="checkpoint")
    assert stop_mode(tmp_path) == "checkpoint"
    assert is_cooperative_stop(stop_mode(tmp_path))
    payload = json.loads((tmp_path / "stop.json").read_text(encoding="utf-8"))
    assert payload["mode"] == "checkpoint"
    request_stop(tmp_path, mode="end_of_turn")
    assert stop_mode(tmp_path) == "end_of_turn"
    assert is_cooperative_stop(stop_mode(tmp_path))


def test_v7_uncapped_run_past_forty_lead_calls(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v7-uncapped")
    try:
        fake = ScriptedChatModel(responses=_inspect_script(45))
        result = run_dry_v5(
            state,
            fake,
            via="loop",
            agent_name="V8",
            config=_v7_config(),
            recording_id="uploaded:demo/zero_beat_039c",
        )
        assert fake.cursor == 46
        assert result.model_calls > 40
        assert result.stopped_reason != "max_iterations"
        assert result.stopped_reason in {"no_tool_calls", "completed"}
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v7_end_of_turn_stops_after_current_turn(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v7-eot")
    try:
        run_dir = state.run_dir

        class StopAfterTwo(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                if self.cursor == 2:
                    request_stop(run_dir, mode="end_of_turn")
                return result

        fake = StopAfterTwo(responses=_inspect_script(8))
        result = run_dry_v5(
            state,
            fake,
            via="loop",
            agent_name="V8",
            config=_v7_config(),
            recording_id="uploaded:demo/zero_beat_039c",
        )
        assert fake.cursor <= 3
        assert fake.cursor >= 2
        assert result.stopped_reason == "should_stop"
        assert (run_dir / MESSAGES_FILENAME).is_file()
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v7_honours_legacy_checkpoint_stop_file(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v7-ckpt-file")
    try:
        run_dir = state.run_dir

        class StopAfterTwo(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                if self.cursor == 2:
                    request_stop(run_dir, mode="checkpoint")
                return result

        fake = StopAfterTwo(responses=_inspect_script(8))
        result = run_dry_v5(
            state,
            fake,
            via="loop",
            agent_name="V8",
            config=_v7_config(),
            recording_id="uploaded:demo/zero_beat_039c",
        )
        assert fake.cursor <= 3
        assert fake.cursor >= 2
        assert result.stopped_reason == "should_stop"
        assert stop_mode(run_dir) == "checkpoint"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v6_end_of_turn_matches_checkpoint_stop(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v6-eot")
    try:
        run_dir = state.run_dir

        class StopAfterTwo(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                if self.cursor == 2:
                    request_stop(run_dir, mode="end_of_turn")
                return result

        fake = StopAfterTwo(responses=_inspect_script(8))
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


def test_v7_immediate_stop_aborts_within_the_turn(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v7-imm")
    try:
        run_dir = state.run_dir
        started = threading.Event()
        release = threading.Event()
        outcome: dict[str, object] = {}

        class BlockOnSecond(ScriptedChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                if self.cursor == 1:
                    started.set()
                    release.wait()
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

        fake = BlockOnSecond(responses=_inspect_script(8))

        def _run() -> None:
            try:
                outcome["result"] = run_dry_v5(
                    state,
                    fake,
                    via="loop",
                    agent_name="V8",
                    config=_v7_config(),
                    recording_id="uploaded:demo/zero_beat_039c",
                )
            except BaseException as exc:
                outcome["error"] = exc

        worker = threading.Thread(target=_run)
        worker.start()
        started.wait()
        request_stop(run_dir, mode="immediate")
        release.set()
        worker.join()
        assert isinstance(outcome.get("error"), RunStopped)
        assert fake.cursor <= 3
        assert fake.cursor >= 1
        assert (run_dir / MESSAGES_FILENAME).is_file()
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v7_stubbed_cost_hook_writes_incomplete_open_branches(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "v7-cost")
    try:
        paid = {"n": 0}

        def begin() -> bool:
            paid["n"] += 1
            if paid["n"] > 3:
                raise CostLimitReached()
            return True

        fake = ScriptedChatModel(responses=_inspect_script(20))
        hook = EvaluationCostHook(begin=begin, end=lambda: None, mirror=lambda *_a, **_k: None)
        with evaluation_cost_hook(hook):
            result = run_dry_v5(
                state,
                fake,
                via="loop",
                agent_name="V8",
                config=_v7_config(),
                recording_id="uploaded:demo/zero_beat_039c",
            )
        assert result.stopped_reason == "cost_limit"
        assert fake.cursor <= 4
        applied = apply_ledger_fallback_report_if_needed(
            state, stopped_reason=result.stopped_reason
        )
        assert applied
        report = state.read().payload(REPORT_STORE)
        assert report.get("incomplete") is True
        assert report.get("fallback_reason") == "cost limit reached"
        markdown = report_markdown(state)
        assert "Still-open" in markdown
        assert "Long_QT" in markdown or "Long QT" in markdown
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_builder_v7_run_uses_end_of_turn_stop():
    source = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "graph_building"
        / "agents"
        / "V7"
        / "run.py"
    ).read_text(encoding="utf-8")
    assert "checkpoint_stop_at_turn=True" in source
    assert "Stopped at end of turn" in source
