"""STA-194: shared ask_worker resume for tree, signal-check, and qualifier workers."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ecgpipeline.worker_threads import list_resumable_worker_ids, thread_path
from graph_building.control import clear_stop, request_stop
from reasoning.freeze import reeval_pending
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.lead_tools import make_worker_lead_tools
from reasoning.qualifier_eval import (
    IdleQualifierEvalModel,
    load_facts,
    run_qualifier_eval_phase,
)
from reasoning.run_overrides import load_overrides
from reasoning.run_state import (
    CASE_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)
from reasoning.signal_check import IdleSignalCheckModel, run_signal_check_phase
from reasoning.worker_log import load_worker_events
from reasoning.worker_spec import derived_worker_id
from reasoning.workers import STATUS_FINISHED, load_worker_thread, run_worker
from tests.reasoning.test_lead_tools import _loads, _tools
from tests.reasoning.test_qualifier_eval import (
    DX,
    Q_TEXT,
    _add_text,
    _base_graph,
    _case,
    _documents,
    _fired_rule,
    _state,
)
from tests.reasoning.test_reasoning_workers import (
    CONDUCTION_ID,
    ISCHAEMIA_ID,
    RHYTHM_ID,
    _returning_model,
    _seed_linked,
    _tree_wid,
)
from tests.reasoning.test_signal_check import (
    ST_NODE,
    _feature_values,
    _rerun_window,
    _seed_window_run,
)
from tests.reasoning.test_sta158_lead_corrections import _resume_edit_model


class _DelayedScripted(ScriptedChatModel):
    delay_s: float = 0.15

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.cursor == 0 and self.delay_s:
            time.sleep(self.delay_s)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _override_on_resume_model(diagnosis: str, rule: str, *, call_id: str) -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[
            ai_tool_call(
                "override_rule",
                {
                    "rule": rule,
                    "beats": "all",
                    "value": False,
                    "reason": f"Paced beats; {call_id} not readable.",
                    "propagate": False,
                },
                call_id=f"ov-{call_id}",
            ),
            ai_tool_call(
                "return_result",
                {
                    "verdict": "absent",
                    "reasoning": f"{diagnosis} criterion does not hold on this window.",
                    "concerns": [],
                    "report_snippet": f"{diagnosis} is absent on this window.",
                },
                call_id=f"ret-{call_id}",
            ),
            ai_stop("Returned."),
        ]
    )


def _delayed_override_model(diagnosis: str, rule: str, *, call_id: str) -> _DelayedScripted:
    return _DelayedScripted(
        delay_s=0.2,
        responses=[
            ai_tool_call(
                "override_rule",
                {
                    "rule": rule,
                    "beats": "all",
                    "value": False,
                    "reason": f"Paced beats; {call_id} not readable.",
                    "propagate": False,
                },
                call_id=f"ov-{call_id}",
            ),
            ai_tool_call(
                "return_result",
                {
                    "verdict": "absent",
                    "reasoning": f"{diagnosis} criterion does not hold on this window.",
                    "concerns": [],
                    "report_snippet": f"{diagnosis} is absent on this window.",
                },
                call_id=f"ret-{call_id}",
            ),
            ai_stop("Returned."),
        ],
    )


def test_tree_ask_worker_override_marks_tree_pending(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        first = run_worker(
            state,
            CONDUCTION_ID,
            llm=_returning_model(CONDUCTION_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert first.status == STATUS_FINISHED
        thread = load_worker_thread(state.run_dir, _tree_wid(CONDUCTION_ID))
        assert thread
        tools = _tools(
            state,
            llm=_override_on_resume_model(CONDUCTION_ID, "cond_rule", call_id="tree-resume"),
            graph=graph,
        )
        description = tools["ask_worker"].description or ""
        assert "Example:" in description
        assert "phrase the question as a question" in description.lower()
        payload = _loads(
            tools["ask_worker"].invoke(
                {
                    "worker_id": _tree_wid(CONDUCTION_ID),
                    "question": "Does paced rhythm change this tree?",
                }
            )
        )
        assert payload["diagnosis"] == CONDUCTION_ID
        assert payload["state"] == "done"
        assert payload.get("tree_pending") is True
        pending = reeval_pending(state)
        assert any(item.get("id") == CONDUCTION_ID for item in pending)
        overrides = load_overrides(state)
        assert overrides["entries"]
        continued = load_worker_thread(state.run_dir, _tree_wid(CONDUCTION_ID))
        assert len(continued) > len(thread)
        kinds = [row["kind"] for row in load_worker_events(state.run_dir, _tree_wid(CONDUCTION_ID))]
        assert "resumed" in kinds
        assert "answer" in kinds
        assert "result" in kinds
        last_human = [item for item in continued if getattr(item, "type", "") == "human"][-1]
        assert "Does paced rhythm change this tree?" in str(getattr(last_human, "content", "") or "")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_signal_check_ask_worker_reruns_math(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "sc", window)
    try:
        run_signal_check_phase(
            state,
            llm=IdleSignalCheckModel(),
            graph=window.graph,
        )
        sc_id = derived_worker_id("signal_check", "signal_check")
        thread = load_worker_thread(state.run_dir, sc_id)
        assert thread
        tools = _tools(
            state,
            llm=_resume_edit_model(),
            graph=window.graph,
        )
        payload = _loads(
            tools["ask_worker"].invoke(
                {
                    "worker_id": sc_id,
                    "question": "Does V2 look clipped on beats 1-2?",
                }
            )
        )
        assert payload["status"] == "finished"
        assert payload.get("reran") is True
        assert payload.get("pending")
        st_after = _feature_values(state.read().payload(CASE_STORE), ST_NODE)
        assert st_after
        assert all(value == 1.0 for value in st_after.values())
        continued = load_worker_thread(state.run_dir, sc_id)
        assert len(continued) > len(thread)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_qualifier_ask_worker_updates_facts_and_pending_trees(tmp_path: Path):
    graph = _base_graph()
    _add_text(graph)
    case = _case(graph, documents=_documents())
    state = _state(tmp_path, case)
    worker_id = derived_worker_id("qualifier_eval", Q_TEXT)
    try:
        facts = run_qualifier_eval_phase(
            state,
            llm=IdleQualifierEvalModel(applies=True, reason="Referral names a pacemaker.", evidence=["doc:referral_note"]),
            graph=graph,
            visualization=[_fired_rule()],
        )
        assert facts[Q_TEXT]["applies"] is True
        saved = state.run_dir / "steps" / f"qualifier%3A{Q_TEXT}" / "messages.jsonl"
        before = len(saved.read_text(encoding="utf-8").splitlines())
        assert before
        tools = _tools(
            state,
            llm=IdleQualifierEvalModel(applies=False, reason="No habitus mention on this case."),
            graph=graph,
        )
        payload = _loads(
            tools["ask_worker"].invoke(
                {
                    "worker_id": worker_id,
                    "question": "Does the referral still name that body habitus?",
                }
            )
        )
        assert payload.get("facts_updated") is True
        assert payload.get("applies") is False
        assert DX in (payload.get("pending_trees") or [])
        stored = load_facts(state)
        assert stored[Q_TEXT]["applies"] is False
        pending = reeval_pending(state)
        assert any(item.get("id") == DX for item in pending)
        assert len(saved.read_text(encoding="utf-8").splitlines()) > before
        assert not (state.run_dir / "workers" / "qualifier_eval%3Aq_habitus").exists()
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_parallel_ask_worker_same_id_serializes_thread_and_ids(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        run_worker(
            state,
            CONDUCTION_ID,
            llm=_returning_model(CONDUCTION_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        q1 = "Does paced rhythm change this tree?"
        q2 = "Does a wide QRS change this tree?"
        tools_a = make_worker_lead_tools(
            state,
            llm=_delayed_override_model(CONDUCTION_ID, "cond_rule", call_id="a"),
            graph=graph,
        )
        tools_b = make_worker_lead_tools(
            state,
            llm=_delayed_override_model(CONDUCTION_ID, "cond_rule", call_id="b"),
            graph=graph,
        )
        by_name_a = {item.name: item for item in tools_a}
        by_name_b = {item.name: item for item in tools_b}

        def _call(tool, question):
            return tool.invoke({"worker_id": _tree_wid(CONDUCTION_ID), "question": question})

        with ThreadPoolExecutor(max_workers=2) as pool:
            future_a = pool.submit(_call, by_name_a["ask_worker"], q1)
            future_b = pool.submit(_call, by_name_b["ask_worker"], q2)
            first = _loads(future_a.result())
            second = _loads(future_b.result())
        assert first["state"] == "done"
        assert second["state"] == "done"
        contents = [
            str(getattr(item, "content", "") or "")
            for item in load_worker_thread(state.run_dir, _tree_wid(CONDUCTION_ID))
        ]
        blob = "\n".join(contents)
        assert q1 in blob
        assert q2 in blob
        idx1 = blob.find(q1)
        idx2 = blob.find(q2)
        assert idx1 >= 0 and idx2 >= 0
        answers = [
            row for row in load_worker_events(state.run_dir, _tree_wid(CONDUCTION_ID)) if row.get("kind") == "answer"
        ]
        assert len(answers) == 2
        ids = [
            str(item.get("id") or "")
            for item in (load_overrides(state).get("entries") or [])
            if isinstance(item, dict)
        ]
        assert ids
        assert len(ids) == len(set(ids))
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_stop_continue_ask_worker_loads_saved_thread(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    run_dir = state.run_dir
    try:
        first = run_worker(
            state,
            CONDUCTION_ID,
            llm=_returning_model(CONDUCTION_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert first.status == STATUS_FINISHED
        assert thread_path(run_dir, _tree_wid(CONDUCTION_ID)).is_file()
        state.persist()
        request_stop(run_dir, mode="checkpoint")
        discard_reasoning_run_state(run_dir)
        clear_stop(run_dir)
        continued = ReasoningRunState.load(run_dir)
        tools = _tools(
            continued,
            llm=_returning_model(CONDUCTION_ID),
            graph=graph,
        )
        payload = _loads(
            tools["ask_worker"].invoke(
                {
                    "worker_id": _tree_wid(CONDUCTION_ID),
                    "question": "Does this tree still stand?",
                }
            )
        )
        assert payload["diagnosis"] == CONDUCTION_ID
        assert payload["state"] == "done"
        kinds = [row["kind"] for row in load_worker_events(run_dir, _tree_wid(CONDUCTION_ID))]
        assert "resumed" in kinds
    finally:
        discard_reasoning_run_state(run_dir)


def test_unknown_and_missing_thread_errors_list_valid_ids(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        run_worker(
            state,
            CONDUCTION_ID,
            llm=_returning_model(CONDUCTION_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        run_worker(
            state,
            RHYTHM_ID,
            llm=_returning_model(RHYTHM_ID),
            graph=graph,
            wave=0,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        tools = _tools(state, llm=_returning_model(ISCHAEMIA_ID), graph=graph)
        unknown = tools["ask_worker"].invoke(
            {"worker_id": "not_a_worker", "question": "Does this tree change?"}
        )
        assert unknown.startswith("Error:")
        assert "not_a_worker" in unknown
        assert _tree_wid(CONDUCTION_ID) in unknown
        assert _tree_wid(RHYTHM_ID) in unknown
        assert "Start a new worker instead" in unknown
        thread_path(state.run_dir, _tree_wid(CONDUCTION_ID)).unlink()
        missing = tools["ask_worker"].invoke(
            {"worker_id": _tree_wid(CONDUCTION_ID), "question": "Does this tree change?"}
        )
        assert missing.startswith("Error:")
        assert "has no stored thread" in missing
        assert _tree_wid(RHYTHM_ID) in missing
        assert "Start a new worker instead" in missing
        assert _tree_wid(CONDUCTION_ID) not in list_resumable_worker_ids(state.run_dir)
    finally:
        discard_reasoning_run_state(state.run_dir)
