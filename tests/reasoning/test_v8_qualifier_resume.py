"""A resumed qualifier phase re-sends only what was never successfully judged.

Measured on a real run (attempt at-0b4db9b1...): the phase ran again on every
resume and sent every qualifier to the model again. With the restarted-worker
clock fixed, each resume would run all of them to completion, so the phase now
seeds its facts from the stored ones.
"""

from __future__ import annotations

from pathlib import Path

import time

import pytest
from langchain_core.outputs import ChatResult

from reasoning.harness import ScriptedChatModel
from reasoning.qualifier_eval import (
    SOURCE_JUDGED,
    IdleQualifierEvalModel,
    evaluation_waves,
    is_judged_fact,
    load_facts,
    run_qualifier_eval_phase,
    text_qualifiers_in_scope,
)
from reasoning.run_state import discard_reasoning_run_state
from reasoning.worker_lifecycle import WorkerTimedOut
from tests.reasoning.test_qualifier_eval import (
    Q_TEXT,
    _add_text,
    _base_graph,
    _case,
    _documents,
    _fired_rule,
    _state,
)

Q_OTHER = "q_other"


class _Raising(ScriptedChatModel):
    """A model whose call fails the way a worker's call can."""

    error: Exception = RuntimeError("provider failed")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise self.error


class _Abort(Exception):
    """Ends the phase part-way, as a stopped or crashed run does."""


def _setup(tmp_path: Path):
    graph = _base_graph()
    _add_text(graph, Q_TEXT, text="Context names obesity.")
    _add_text(graph, Q_OTHER, text="Context names a pericardial effusion.")
    case = _case(graph, documents=_documents())
    return graph, _state(tmp_path, case), case


def _phase(state, graph, make) -> dict:
    return run_qualifier_eval_phase(
        state, llm=make, graph=graph, visualization=[_fired_rule()]
    )


def _judging(called: list[str], *, failing: dict[str, Exception] | None = None):
    failing = failing or {}

    def make(qid: str):
        called.append(qid)
        if qid in failing:
            return _Raising(responses=[], error=failing[qid])
        return IdleQualifierEvalModel(applies=True, reason="judged", evidence=["doc:referral_note"])

    return make


def test_judged_qualifier_is_not_sent_again_after_a_resume(tmp_path: Path) -> None:
    graph, state, _case_store = _setup(tmp_path)
    try:
        first: list[str] = []
        _phase(state, graph, _judging(first))
        assert sorted(first) == sorted([Q_TEXT, Q_OTHER])

        second: list[str] = []
        facts = _phase(state, graph, _judging(second))

        assert second == [], "a judged qualifier must cost zero model calls on resume"
        assert is_judged_fact(facts[Q_TEXT]) and is_judged_fact(facts[Q_OTHER])
    finally:
        discard_reasoning_run_state(state.run_dir)


@pytest.mark.parametrize(
    "error",
    [WorkerTimedOut("wall-clock timeout (300s)"), RuntimeError("provider failed")],
    ids=["timed_out", "errored"],
)
def test_timed_out_or_errored_qualifier_is_run_again(tmp_path: Path, error: Exception) -> None:
    graph, state, _case_store = _setup(tmp_path)
    try:
        first: list[str] = []
        facts = _phase(state, graph, _judging(first, failing={Q_OTHER: error}))
        assert facts[Q_OTHER].get("failed") is True
        # A failed judge is undetermined, never "does not apply".
        assert facts[Q_OTHER]["outcome"] == "undetermined"
        assert facts[Q_OTHER]["applies"] is None
        assert not is_judged_fact(facts[Q_OTHER])
        assert is_judged_fact(facts[Q_TEXT])

        second: list[str] = []
        facts = _phase(state, graph, _judging(second))

        assert second == [Q_OTHER], "only the failed qualifier is sent again"
        assert is_judged_fact(facts[Q_OTHER])
        assert facts[Q_OTHER]["source"] == SOURCE_JUDGED
        assert facts[Q_OTHER].get("failed") is None
        assert load_facts(state)[Q_OTHER]["applies"] is True
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_each_judgement_is_saved_before_the_next_qualifier_starts(tmp_path: Path) -> None:
    graph, state, case = _setup(tmp_path)
    wave = evaluation_waves(graph, text_qualifiers_in_scope(case, graph))[0]
    first_qid, second_qid = wave[0], wave[1]
    try:
        seen: list[str] = []

        def make(qid: str):
            seen.append(qid)
            if qid == second_qid:
                # Judges run in parallel: wait until the first one is stored.
                deadline = time.monotonic() + 10
                while not is_judged_fact(load_facts(state).get(first_qid)):
                    assert time.monotonic() < deadline, "the first judgement was never saved"
                    time.sleep(0.01)
                raise _Abort("the run stopped before the second qualifier")
            return IdleQualifierEvalModel(applies=True, reason="judged", evidence=["doc:referral_note"])

        with pytest.raises(_Abort):
            _phase(state, graph, make)
        assert sorted(seen) == sorted([first_qid, second_qid])
        assert is_judged_fact(load_facts(state).get(first_qid)), "the first judgement was lost"

        resumed: list[str] = []
        _phase(state, graph, _judging(resumed))
        assert resumed == [second_qid]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_a_failed_fact_is_not_a_judgement() -> None:
    assert is_judged_fact({"source": SOURCE_JUDGED, "applies": True})
    assert not is_judged_fact({"source": SOURCE_JUDGED, "applies": False, "failed": True})
    assert not is_judged_fact({"source": "code", "applies": True})
    assert not is_judged_fact(None)
