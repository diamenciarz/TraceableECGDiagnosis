"""Case B item 6: condition judges are one model call per qualifier, in parallel.

Real pool, real facts store, real prompts, real tools. Only the provider is a
scripted chat model. ``undetermined`` is carried through ``inspect_diagnosis``,
the tree-worker result, the report change line and pre-close.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable

import networkx as nx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from app.evaluation_cost import job_budget, load_rows
from reasoning.case_builder import build_case_store
from reasoning.preclose import STATUS_OPEN, STATUS_PRESENT, preclose_uncontested_rows
from reasoning.qualifier_eval import (
    SOURCE_JUDGED,
    fact_row,
    load_facts,
    run_qualifier_eval_phase,
    save_facts,
)
from reasoning.qualifier_judge import judge_counts, judge_messages, qualifier_tail, return_condition
from reasoning.read_tools import inspect_diagnosis
from reasoning.report_wiki import format_change_line
from reasoning.run_overrides import load_overrides
from reasoning.run_state import discard_reasoning_run_state
from reasoning.tree_overrides import tree_needs_worker
from reasoning.worker_return import complete_worker_result, worker_result_is_changed_or_uncertain
from run_records.log import read_run_log
from tests.reasoning.test_qualifier_eval import (
    DX,
    Q_PARENT,
    Q_TEXT,
    _add_parent_child,
    _add_text,
    _base_graph,
    _beats,
    _case,
    _documents,
    _fired_rule,
    _state,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "caseB"
MISSING_INPUT = "No statement says whether the patient is obese."


def _answer(outcome: Any, reason: str = "Judged.", evidence: list[str] | None = None, **extra: Any) -> AIMessage:
    args: dict[str, Any] = {"outcome": outcome, "reason": reason, "evidence": evidence or []}
    args.update(extra)
    return AIMessage(
        content="",
        tool_calls=[{"name": "return_condition", "args": args, "id": "call-1", "type": "tool_call"}],
    )


class ScriptedJudge(BaseChatModel):
    """Provider stand-in: ``respond(messages) -> AIMessage``. Thread safe; records every call."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    respond: Any
    calls: list = []
    bound: list = []
    lock: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted-judge"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        del stop, run_manager, kwargs
        with self.lock:
            self.calls.append(list(messages))
        message = self.respond(list(messages))
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0}
        message = message.model_copy(update={"response_metadata": {"token_usage": usage}})
        return ChatResult(generations=[ChatGeneration(message=message)], llm_output={"token_usage": usage})

    def bind_tools(self, tools, **kwargs):
        del kwargs
        with self.lock:
            self.bound.append([getattr(item, "name", item) for item in tools])
        return self


def _judge(respond: Callable[[list], AIMessage]) -> ScriptedJudge:
    return ScriptedJudge(respond=respond, calls=[], bound=[], lock=threading.Lock())


def _phase(state, graph, model, *, config=None):
    return run_qualifier_eval_phase(
        state,
        llm=lambda qid: model,
        graph=graph,
        visualization=[_fired_rule()],
        config=config,
    )


def _setup(tmp_path: Path, qids: list[str]):
    graph = _base_graph()
    for qid in qids:
        _add_text(graph, qid, text=f"Context names {qid}.")
    case = _case(graph, documents=_documents())
    return graph, _state(tmp_path, case)


def _events(state, name: str) -> list[dict]:
    return [row for row in read_run_log(state.run_dir) if row.get("event") == name]


# --- prompt ------------------------------------------------------------------


def test_prompt_contains_everything() -> None:
    graph = nx.read_graphml(FIXTURES / "lead_context_slice.graphml")
    qid = next(n for n, d in graph.nodes(data=True) if d.get("type") == "Qualifier" and d.get("sources"))
    context = (FIXTURES / "context_077c-t243.txt").read_text(encoding="utf-8")
    case = {
        "reads": {
            "patient": {
                "age": {"present": True, "value": 61, "unit": "years"},
                "sex": {"present": True, "value": "M"},
                "chest_pain": {"present": True, "value": True},
                "bmi": {"present": False},
            },
            "documents": {"clinic": {"name": "clinic", "text": context}},
        },
        "evaluability": {"patient_fields": {"missing": ["bmi"]}},
    }
    messages, ids = judge_messages(case, graph, qid, agent_name="V9")
    text = "\n".join(str(message.content) for message in messages)
    assert {"patient:age", "patient:sex", "patient:chest_pain", "doc:clinic"} <= ids
    assert "patient:age = 61 years" in text
    assert "Missing patient fields: bmi" in text
    assert "dull ache across the chest" in text
    assert graph.nodes[qid]["text"][:40] in text
    from graph_building.sources import coerce_sources

    sources = coerce_sources(graph.nodes[qid]["sources"])
    assert sources and all(source in text for source in sources), sources
    for tool in ("inspect_feature", "inspect_diagnosis", "inspect_rule", "search_context", "read_patient"):
        assert tool not in text
    # The only tool a judge is given is the forced answer.
    assert return_condition.name == "return_condition"
    assert qualifier_tail(graph, qid, case).startswith("Qualifier to judge:")


# --- one call per qualifier, in parallel -----------------------------------


def test_52_judges_52_calls_parallel(tmp_path: Path) -> None:
    qids = [f"q_judge_{index:02d}" for index in range(52)]
    graph, state = _setup(tmp_path, qids)
    cap = 8
    gate = threading.Event()
    guard = threading.Lock()
    live = {"now": 0, "peak": 0, "seen": 0}

    def respond(messages):
        with guard:
            live["seen"] += 1
            first = live["seen"] == 1
            live["now"] += 1
            live["peak"] = max(live["peak"], live["now"])
            if live["now"] >= 4:
                gate.set()
        try:
            if not first:
                # Forced, not sampled: nobody answers until 4 are inside at once.
                assert gate.wait(20), "judges did not run in parallel"
            return _answer("applies", "Judged.", ["doc:referral_note"])
        finally:
            with guard:
                live["now"] -= 1

    model = _judge(respond)
    config = {"worker_pool": {"start_width": cap, "max_width": cap}, "qualifier_judge": {"max_in_flight": cap}}
    try:
        facts = _phase(state, graph, model, config=config)
        assert len(model.calls) == 52
        assert 1 < live["peak"] <= cap
        assert all(facts[qid]["outcome"] == "applies" and facts[qid]["source"] == SOURCE_JUDGED for qid in qids)
        stored = load_facts(state)
        assert sorted(q for q in stored if q in qids) == sorted(qids)
        assert model.bound and all(names == ["return_condition"] for names in model.bound)
        counts = _events(state, "qualifier_judges_done")[-1]
        assert counts["judges_failed"] == 0 and counts["judges_undetermined"] == 0
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- validation and retry --------------------------------------------------


def test_invalid_then_valid(tmp_path: Path) -> None:
    graph, state = _setup(tmp_path, [Q_TEXT])
    answers = iter([_answer("yes", "Looks right.", applies="yes"), _answer("applies", "Referral names obesity.", ["doc:referral_note"])])
    model = _judge(lambda messages: next(answers))
    prices = {"fetched_at": "2026-12-02T00:00:00+00:00"}
    try:
        with job_budget(1.0, run_path=tmp_path / "job", prices=prices):
            facts = _phase(state, graph, model)
        assert len(model.calls) == 2
        retry_conversation = model.calls[1]
        assert 'outcome="yes" must be one of applies, does_not_apply, undetermined' in str(retry_conversation[-1].content)
        assert facts[Q_TEXT]["outcome"] == "applies" and not facts[Q_TEXT].get("failed")
        events = _events(state, "qualifier_judge_retry")
        assert len(events) == 1 and events[0]["qualifier"] == Q_TEXT and events[0]["attempt"] == 1
        retries = [row for row in load_rows(tmp_path / "job") if row.get("kind") == "retry"]
        assert len(retries) == 1 and retries[0]["reason"] == "invalid_body"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_applies_with_empty_evidence_is_a_validation_error_and_retries(tmp_path: Path) -> None:
    """Spec item 6: empty evidence is allowed only for does_not_apply / undetermined."""
    graph, state = _setup(tmp_path, [Q_TEXT])
    answers = iter([_answer("applies", "Looks right."), _answer("applies", "Referral names obesity.", ["doc:referral_note"])])
    model = _judge(lambda messages: next(answers))
    try:
        facts = _phase(state, graph, model)
        assert len(model.calls) == 2
        assert "evidence must name at least one id when outcome is applies" in str(model.calls[1][-1].content)
        assert facts[Q_TEXT]["outcome"] == "applies" and not facts[Q_TEXT].get("failed")
        assert len(_events(state, "qualifier_judge_retry")) == 1
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_empty_evidence_stays_valid_for_does_not_apply_and_undetermined() -> None:
    from reasoning.qualifier_judge import validate_answer

    for outcome in ("does_not_apply", "undetermined"):
        answer, error = validate_answer(_answer(outcome, "Nothing says so."), {"doc:referral_note"})
        assert error == "" and answer is not None and answer["evidence"] == []
    answer, error = validate_answer(_answer("applies", "Says so."), {"doc:referral_note"})
    assert answer is None and "applies" in error


def test_evidence_ids_must_exist(tmp_path: Path) -> None:
    graph, state = _setup(tmp_path, [Q_TEXT])
    answers = iter([_answer("applies", "Cited a note.", ["note:9"]), _answer("applies", "Cited the document.", ["doc:referral_note"])])
    model = _judge(lambda messages: next(answers))
    try:
        facts = _phase(state, graph, model)
        assert len(model.calls) == 2
        assert 'evidence[0]="note:9" is not in the prompt' in str(model.calls[1][-1].content)
        assert facts[Q_TEXT]["reads"] == ["doc:referral_note"]
        assert len(_events(state, "qualifier_judge_retry")) == 1
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_invalid_twice_fails_fact(tmp_path: Path) -> None:
    graph, state = _setup(tmp_path, [Q_TEXT, "q_other"])

    def broken(messages):
        text = str(messages[2].content)
        return _answer("maybe") if Q_TEXT in text and "q_other" not in text else _answer("applies", "Fine.", ["doc:referral_note"])

    first = _judge(broken)
    try:
        facts = _phase(state, graph, first)
        row = facts[Q_TEXT]
        assert row["failed"] is True
        assert row["outcome"] == "undetermined"
        assert row["applies"] is None  # never applies=False
        assert "outcome" in row["error"]
        assert facts["q_other"]["outcome"] == "applies"
        counts = _events(state, "qualifier_judges_done")[-1]
        assert counts["judges_failed"] == 1 and counts["judges_undetermined"] == 1
        entry = next(e for e in load_overrides(state)["entries"] if e.get("qualifier") == Q_TEXT)
        assert "undetermined" in format_change_line(entry)
        second = _judge(lambda messages: _answer("applies", "Now fine.", ["doc:referral_note"]))
        facts = _phase(state, graph, second)
        assert len(second.calls) == 1, "a rerun redoes only the failed judge"
        assert facts[Q_TEXT]["outcome"] == "applies" and not facts[Q_TEXT].get("failed")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_judge_counts_reach_eval_status_and_the_report(tmp_path: Path) -> None:
    """Spec item 6: eval status carries both counts and the report lists the failed and undetermined judges."""
    from reasoning.qualifier_eval import QUALIFIER_FACTS_STORE
    from reasoning.report_render import render_changes_during_review
    from reasoning.run_state import CASE_STORE

    graph, state = _setup(tmp_path, [Q_TEXT, "q_other", "q_third"])

    def respond(messages):
        text = str(messages[2].content)
        if "q_other" in text:
            return _answer("undetermined", MISSING_INPUT)
        if "q_third" in text:
            return _answer("applies", "Fine.", ["doc:referral_note"])
        return _answer("maybe")

    try:
        facts = _phase(state, graph, _judge(respond))
        status = state.read().payload(QUALIFIER_FACTS_STORE)["status"]
        assert dict(status) == judge_counts(facts)
        assert status["judges_failed"] == 1 and status["judges_undetermined"] == 2
        section = render_changes_during_review(
            load_overrides(state), case=state.read().payload(CASE_STORE), graph=graph
        )
        fold = next(f for f in section["folds"] if f["id"] == "qualifier_judges")
        assert "1 failed, 2 undetermined" in fold["title"]
        assert f"- {Q_TEXT}: failed" in fold["body"]
        assert f"- q_other: undetermined ({MISSING_INPUT})" in fold["body"]
        assert "q_third" not in fold["body"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_undetermined_is_not_false(tmp_path: Path) -> None:
    graph, state = _setup(tmp_path, [Q_TEXT])
    model = _judge(lambda messages: _answer("undetermined", MISSING_INPUT))
    try:
        facts = _phase(state, graph, model)
        row = facts[Q_TEXT]
        assert row["outcome"] == "undetermined" and row["applies"] is None
        assert row["reason"] == MISSING_INPUT and not row.get("failed")
        assert judge_counts(facts)["judges_undetermined"] == 1
        assert _events(state, "qualifier_judges_done")[-1]["judges_undetermined"] == 1
        # Judged, but not a settled judgement: a rerun asks again.
        again = _judge(lambda messages: _answer("does_not_apply", "No."))
        facts = _phase(state, graph, again)
        assert len(again.calls) == 1 and facts[Q_TEXT]["outcome"] == "does_not_apply"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_parent_false_skips_call(tmp_path: Path) -> None:
    graph = _base_graph()
    _add_parent_child(graph, child_boolean=False)
    state = _state(tmp_path, _case(graph, documents=_documents()))
    model = _judge(lambda messages: _answer("does_not_apply", "No pacemaker."))
    try:
        facts = _phase(state, graph, model)
        assert len(model.calls) == 1, "the child of a false parent makes no call"
        assert facts[Q_PARENT]["outcome"] == "does_not_apply"
        child = next(f for qid, f in facts.items() if qid != Q_PARENT and f.get("source") == "code")
        assert child["outcome"] == "does_not_apply"
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- undetermined through the real consumers -------------------------------


def _undetermined_case(tmp_path: Path):
    graph = _base_graph()
    _add_text(graph)
    case = _case(graph, documents=_documents())
    fact = fact_row(
        Q_TEXT,
        outcome="undetermined",
        source=SOURCE_JUDGED,
        reason=MISSING_INPUT,
        targets=[DX],
    )
    case["qualifier_facts"] = {Q_TEXT: fact}
    return graph, case, fact


def test_inspect_diagnosis_lists_undetermined_qualifier(tmp_path: Path) -> None:
    _graph, case, _fact = _undetermined_case(tmp_path)
    payload = json.loads(inspect_diagnosis(case, [DX]))
    rows = {row["id"]: row for row in payload["diagnoses"][0].get("qualifiers") or []}
    assert Q_TEXT in rows, "an undetermined qualifier must not be omitted as if it did not apply"
    assert rows[Q_TEXT]["outcome"] == "undetermined"
    assert rows[Q_TEXT]["applies"] is None
    assert rows[Q_TEXT]["reason"] == MISSING_INPUT


def test_tree_worker_view_names_undetermined_qualifier(tmp_path: Path) -> None:
    graph, case, fact = _undetermined_case(tmp_path)
    state = _state(tmp_path, case)
    try:
        save_facts(state, {Q_TEXT: fact}, case=state.read().payload("case"))
        assert tree_needs_worker(state, DX, graph=graph), "not 'no active qualifiers'"
        result = complete_worker_result(
            state, DX, {"verdict": "present", "reasoning": "Math stands."}, graph=graph
        )
        assert result["qualifiers_undetermined"] == [{"qualifier": Q_TEXT, "reason": MISSING_INPUT}]
        assert worker_result_is_changed_or_uncertain(state, DX, result, graph=graph)
        assert not result["refs"] or all(Q_TEXT not in ref for ref in result["refs"])
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_report_qualifier_change_line_shows_undetermined() -> None:
    before = fact_row(Q_TEXT, applies=True, source=SOURCE_JUDGED)
    entry = {
        "kind": "qualifier",
        "qualifier": Q_TEXT,
        "applies": None,
        "outcome": "undetermined",
        "before": before,
        "reason": MISSING_INPUT,
    }
    line = format_change_line(entry)
    assert "applies → undetermined" in line
    assert "false" not in line


def test_preclose_keeps_row_open_for_undetermined() -> None:
    graph = _base_graph()
    _add_text(graph)
    visualization = [_fired_rule()]
    case = build_case_store(graph, visualization=visualization, beats=_beats(3))
    fact = fact_row(Q_TEXT, outcome="undetermined", source=SOURCE_JUDGED, reason=MISSING_INPUT, targets=[DX])
    case["qualifier_facts"] = {Q_TEXT: fact}
    rows = preclose_uncontested_rows(case, graph=graph, visualization=visualization)["rows"]
    assert rows[DX]["status"] == STATUS_OPEN
    case["qualifier_facts"] = {Q_TEXT: fact_row(Q_TEXT, applies=False, source=SOURCE_JUDGED, targets=[DX])}
    rows = preclose_uncontested_rows(case, graph=graph, visualization=visualization)["rows"]
    assert rows[DX]["status"] == STATUS_PRESENT
