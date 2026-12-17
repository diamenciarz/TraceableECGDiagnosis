"""STA-317: V7 WorkerSpec (6 settings) replaces WorkerKind. V6 stays on WorkerKind."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from reasoning.context_tabs import (
    CONTEXT_TABS_SPEC,
    CONTEXT_TABS_SPEC_PATIENT,
    CONTEXT_TABS_SPEC_SIGNAL,
    kind_for_scope,
    run_context_tabs_worker,
)
from reasoning.harness import (
    LONG_QT_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    idle_signal_check_script,
    seed_zero_beat_run,
)
from reasoning.lead_worker import WorkerKind
from reasoning.run_state import discard_reasoning_run_state
from reasoning.signal_check import SIGNAL_CHECK_SPEC, run_signal_check_worker
from reasoning.turn_loop import load_package_config
from reasoning.worker_log import load_worker_events, load_worker_index, worker_item_id
from reasoning.worker_spec import WorkerSpec, derived_worker_id, is_v7_agent, worker_id_of
from reasoning.workers import TREE_SPEC, resume_worker, run_worker, tree_kind_for

QID = "q_habitus"
REMOVED_KIND_FIELDS = frozenset(
    {
        "missing_thread_error",
        "restore_wave",
        "normalize_resume_message",
        "resume_event_payload",
        "no_result_error",
        "worker_id_for",
        "role",
        "prompt_file",
        "skill_names",
        "system_id",
        "make_tools",
        "bind_result_tools",
        "own_message",
        "build_prefix",
        "parse_outcome",
    }
)
SPEC_FIELDS = frozenset(
    {
        "name",
        "prompt",
        "skills",
        "tools",
        "output",
        "task_message",
        "include_shared_case",
        "before_resume",
        "after_resume",
    }
)
V7_SPECS = (
    TREE_SPEC,
    SIGNAL_CHECK_SPEC,
    CONTEXT_TABS_SPEC,
    CONTEXT_TABS_SPEC_PATIENT,
    CONTEXT_TABS_SPEC_SIGNAL,
)


def _outcome_core(outcome) -> dict:
    return {
        "diagnosis": outcome.diagnosis,
        "status": outcome.status,
        "verdict": outcome.verdict,
        "argument": outcome.argument,
        "error": outcome.error,
        "question": outcome.question,
        "report_snippet": outcome.report_snippet,
    }


def _tree_script():
    return [
        ai_tool_call(
            "return_result",
            {
                "verdict": "undetermined",
                "reasoning": "Long_QT stays open because age is missing.",
                "concerns": [],
                "report_snippet": "QT cannot be settled on this window.",
            },
            call_id="ret-Long_QT",
        ),
        ai_stop("Returned."),
    ]


def _tabs_script():
    return [
        ai_tool_call("finish_tabs", {}, call_id="tabs-finish"),
        ai_stop("done"),
    ]


def test_v7_specs_are_worker_spec_with_six_settings() -> None:
    names = {spec.name for spec in V7_SPECS}
    assert names == {
        "tree",
        "signal_check",
        "context_tabs",
        "context_tabs_patient",
        "context_tabs_signal",
    }
    for spec in V7_SPECS:
        assert isinstance(spec, WorkerSpec)
        assert not isinstance(spec, WorkerKind)
        assert {item.name for item in fields(spec)} == SPEC_FIELDS
        for removed in REMOVED_KIND_FIELDS:
            assert removed not in {item.name for item in fields(spec)}
        assert spec.name in names


def test_v8_workers_always_use_worker_spec() -> None:
    assert tree_kind_for("V8") is TREE_SPEC
    assert tree_kind_for("V6") is TREE_SPEC
    assert is_v7_agent("V8")
    for spec in V7_SPECS:
        assert isinstance(spec, WorkerSpec)


def test_v8_tree_scripted_run_uses_derived_id(tmp_path: Path) -> None:
    v8 = _run_tree(tmp_path / "v8", "V8")
    try:
        assert v8["worker_id"] == derived_worker_id("tree", LONG_QT_ID)
        assert worker_item_id(v8["worker_id"]) == LONG_QT_ID
        assert v8["core"]["status"] == "finished"
        ids = {str(row.get("id") or "") for row in v8["index"].get("workers") or []}
        assert v8["worker_id"] in ids
        assert "return_result" in v8["tools"]
    finally:
        discard_reasoning_run_state(v8["state"].run_dir)


def test_v8_signal_check_scripted_run_uses_derived_id(tmp_path: Path) -> None:
    v8 = _run_signal(tmp_path / "v8", "V8")
    try:
        assert v8["worker_id"] == derived_worker_id("signal_check", "signal_check")
        assert worker_item_id(v8["worker_id"]) == "signal_check"
        assert v8["core"]["status"] == "finished"
    finally:
        discard_reasoning_run_state(v8["state"].run_dir)


def test_v8_context_tabs_scripted_run(tmp_path: Path) -> None:
    v8 = _run_tabs(tmp_path / "v8", "V8")
    try:
        assert v8["worker_id"] == derived_worker_id("context_tabs", "tabs")
        assert kind_for_scope(None, agent_name="V8") is CONTEXT_TABS_SPEC
        assert kind_for_scope("patient_context", agent_name="V8") is CONTEXT_TABS_SPEC_PATIENT
        assert kind_for_scope("signal_context", agent_name="V8") is CONTEXT_TABS_SPEC_SIGNAL
        assert v8["core"]["status"] == "finished"
    finally:
        discard_reasoning_run_state(v8["state"].run_dir)


def test_v7_tree_reopen_hook_still_runs(tmp_path: Path) -> None:
    state, fixture = seed_zero_beat_run(
        tmp_path / "resume",
        config=load_package_config("V8"),
    )
    try:
        started = run_worker(
            state,
            LONG_QT_ID,
            llm=ScriptedChatModel(responses=_tree_script()),
            graph=fixture.graph,
            agent_name="V8",
            config=load_package_config("V8"),
        )
        assert started.status == "finished"
        resumed = resume_worker(
            state,
            started.worker_id,
            "please continue",
            llm=ScriptedChatModel(responses=_tree_script()),
            graph=fixture.graph,
            agent_name="V8",
            config=load_package_config("V8"),
        )
        assert resumed.status == "finished"
        kinds = [row["kind"] for row in load_worker_events(state.run_dir, started.worker_id)]
        assert "started" in kinds
        assert "resumed" in kinds
        assert "answer" in kinds
        assert worker_id_of(TREE_SPEC, LONG_QT_ID) == started.worker_id
    finally:
        discard_reasoning_run_state(state.run_dir)


def _run_tree(run_dir: Path, agent_name: str) -> dict:
    state, fixture = seed_zero_beat_run(run_dir, config=load_package_config(agent_name))
    llm = ScriptedChatModel(responses=_tree_script())
    outcome = run_worker(
        state,
        LONG_QT_ID,
        llm=llm,
        graph=fixture.graph,
        agent_name=agent_name,
        config=load_package_config(agent_name),
        recording_id=fixture.signal_id,
        graph_label="Graph.graphml",
    )
    kind = tree_kind_for(agent_name)
    return {
        "state": state,
        "tools": list(llm.captured_tool_names),
        "prompt": kind.system_prompt_text(agent_name),
        "core": _outcome_core(outcome),
        "worker_id": outcome.worker_id,
        "index": load_worker_index(state.run_dir),
    }


def _run_signal(run_dir: Path, agent_name: str) -> dict:
    state, fixture = seed_zero_beat_run(run_dir, config=load_package_config(agent_name))
    llm = ScriptedChatModel(responses=idle_signal_check_script())
    outcome = run_signal_check_worker(
        state,
        llm=llm,
        agent_name=agent_name,
        graph=fixture.graph,
    )
    kind = SIGNAL_CHECK_SPEC
    return {
        "state": state,
        "tools": list(llm.captured_tool_names),
        "prompt": kind.system_prompt_text(agent_name),
        "core": _outcome_core(outcome),
        "worker_id": outcome.worker_id,
    }


def _run_tabs(run_dir: Path, agent_name: str) -> dict:
    state, fixture = seed_zero_beat_run(run_dir, config=load_package_config(agent_name))
    llm = ScriptedChatModel(responses=_tabs_script())
    outcome = run_context_tabs_worker(
        state,
        llm=llm,
        agent_name=agent_name,
        graph=fixture.graph,
        records={"labs": [], "meds": [], "visits": []},
    )
    kind = kind_for_scope(None, agent_name=agent_name)
    return {
        "state": state,
        "tools": list(llm.captured_tool_names),
        "prompt": kind.system_prompt_text(agent_name),
        "core": _outcome_core(outcome),
        "worker_id": outcome.worker_id,
    }
