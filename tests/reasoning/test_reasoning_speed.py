"""Reasoning-speed: per-dependency qualifier scheduling, a 429-aware pool at full width.

The provider is a scripted chat model; nothing here calls a real model. The wave schedule
the phase used before is kept below as the oracle: the dependency schedule must give every
qualifier the same prompt, the same skip decision and the same fact.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import networkx as nx
import pytest
from langchain_core.messages import AIMessage

from reasoning.qualifier_eval import (
    _qualifier_parents,
    _skip_if_parent_false,
    boolean_facts,
    evaluation_waves,
    fact_outcome,
    load_facts,
    qualifier_dependencies,
    run_qualifier_eval_phase,
    save_facts,
    text_qualifiers_in_scope,
)
from reasoning.qualifier_judge import judge_messages, run_judges
from reasoning.run_state import CASE_STORE, discard_reasoning_run_state
from tests.reasoning.test_caseB_qualifier_judge import _answer, _judge
from tests.reasoning.test_qualifier_eval import DX, _base_graph, _case, _documents, _fired_rule, _state

HANG_S = 20.0


# --- graph helpers ---------------------------------------------------------------


def _text(graph: nx.DiGraph, qid: str, parents: tuple[str, ...] = ()) -> None:
    graph.add_node(
        qid,
        type="Qualifier",
        text=f"Note {qid}.",
        targets=[DX],
        effect={"kind": "interpret", "how": "read in light of the note"},
        condition={"type": "text", "text": f"Context names {qid}."},
    )
    graph.add_edge(qid, DX, relationship="qualifies")
    for parent in parents:
        graph.add_edge(parent, qid, relationship="triggers")


def _boolean(graph: nx.DiGraph, qid: str, triggers: tuple[str, ...]) -> None:
    graph.add_node(
        qid,
        type="Qualifier",
        activation="triggered",
        text=f"Boolean {qid}.",
        targets=[DX],
        effect={"kind": "interpret", "how": "follow the parent"},
        condition={"type": "boolean", "trigger": list(triggers)},
    )
    graph.add_edge(qid, DX, relationship="qualifies")
    for parent in triggers:
        graph.add_edge(parent, qid, relationship="triggers")


def _qid_of(messages: list) -> str:
    tail = messages[-1].content
    return json.loads(tail.split("Qualifier to judge:\n", 1)[1].split("\n\n", 1)[0])["qualifier"]


def _scripted(outcomes: dict[str, str], *, on_call=None):
    def respond(messages: list) -> AIMessage:
        qid = _qid_of(messages)
        if on_call is not None:
            on_call(qid)
        outcome = outcomes.get(qid, "applies")
        return _answer(outcome, evidence=["doc:referral_note"] if outcome == "applies" else [])

    return _judge(respond)


def _run(tmp_path: Path, graph: nx.DiGraph, model, name: str, *, config=None):
    case = _case(graph, documents=_documents())
    state = _state(tmp_path / name, case)
    facts = run_qualifier_eval_phase(
        state,
        llm=lambda qid: model,
        graph=graph,
        visualization=[_fired_rule()],
        config=config,
    )
    return state, case, facts


def _wave_oracle(state, graph, model, case) -> dict[str, dict[str, Any]]:
    """The judging loop of ``run_qualifier_eval_phase`` before this change, verbatim."""
    visualization = [_fired_rule()]
    scoped = text_qualifiers_in_scope(case, graph)
    facts = boolean_facts(case, graph, visualization=visualization, facts={})
    for wave in evaluation_waves(graph, scoped):
        ready: list[str] = []
        for qid in wave:
            if qid in facts:
                continue
            skipped = _skip_if_parent_false(graph, qid, facts)
            if skipped is not None:
                facts[qid] = skipped
                continue
            ready.append(qid)
        if ready:

            def keep(qid: str, fact: dict[str, Any]) -> None:
                facts[qid] = fact

            run_judges(state, ready, llm_for=lambda qid: model, graph=graph, agent_name="V8", on_fact=keep)
        facts = boolean_facts(case, graph, visualization=visualization, facts=facts)
    facts = boolean_facts(case, graph, visualization=visualization, facts=facts)
    for qid in scoped:
        if qid in facts:
            continue
        skipped = _skip_if_parent_false(graph, qid, facts)
        if skipped is not None:
            facts[qid] = skipped
    return facts


def _shape(facts: dict[str, dict[str, Any]]) -> dict[str, tuple]:
    return {
        qid: (fact_outcome(row), row.get("source"), row.get("applies"), tuple(row.get("reads") or ()))
        for qid, row in sorted(facts.items())
    }


# --- the dependency graph --------------------------------------------------------


def test_dependencies_are_ancestors_in_earlier_waves_only() -> None:
    graph = _base_graph()
    _text(graph, "a")
    _text(graph, "b", ("a",))
    _text(graph, "slow")
    _boolean(graph, "gate", ("b",))
    _text(graph, "c", ("gate",))
    case = _case(graph, documents=_documents())
    scoped = text_qualifiers_in_scope(case, graph)
    deps = qualifier_dependencies(graph, scoped)
    assert deps["a"] == [] and deps["slow"] == []
    assert deps["b"] == ["a"]
    # c reads a boolean gate that reads b. The wave schedule puts c in wave 0 (a boolean gate is no
    # wave edge), where the gate has no fact yet, so c never saw b's result: nothing to wait for.
    assert deps["c"] == []
    # An unrelated qualifier is never awaited, whatever wave it sits in.
    assert all("slow" not in value for value in deps.values())
    waves = evaluation_waves(graph, scoped)
    assert {"slow", "c"} <= set(waves[0]) and "b" in waves[1]


# --- same inputs and decisions as the wave schedule ------------------------------

SHAPES = {
    "chain": [("a", ()), ("b", ("a",)), ("c", ("b",))],
    "diamond": [("a", ()), ("b", ()), ("c", ("a", "b")), ("d", ("c",))],
    "text_boolean_text": [("a", ()), ("bq", ("a",), "boolean"), ("c", ("bq",))],
    "independent_and_chain": [("slow", ()), ("a", ()), ("b", ("a",)), ("c", ("b",))],
}
OUTCOMES = [
    {},
    {"a": "does_not_apply"},
    {"a": "undetermined"},
    {"b": "does_not_apply"},
    {"a": "does_not_apply", "b": "does_not_apply"},
]


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("outcomes", OUTCOMES, ids=lambda item: ",".join(f"{k}={v}" for k, v in item.items()) or "all_apply")
def test_dependency_schedule_matches_wave_schedule(tmp_path: Path, shape: str, outcomes: dict) -> None:
    graph = _base_graph()
    for spec in SHAPES[shape]:
        if len(spec) == 3:
            _boolean(graph, spec[0], spec[1])
        else:
            _text(graph, spec[0], spec[1])
    new_model = _scripted(outcomes)
    state, case, new_facts = _run(tmp_path, graph, new_model, "new")
    old_model = _scripted(outcomes)
    old_state = _state(tmp_path / "old", case)
    try:
        old_facts = _wave_oracle(old_state, graph, old_model, case)
        assert _shape(new_facts) == _shape(old_facts)
        # Same set of qualifiers reached a model, and each saw exactly the same prompt.
        new_prompts = {_qid_of(call): [m.content for m in call] for call in new_model.calls}
        old_prompts = {_qid_of(call): [m.content for m in call] for call in old_model.calls}
        assert new_prompts == old_prompts
        for qid, contents in new_prompts.items():
            expected, _ids = judge_messages(case, graph, qid, agent_name="V8")
            assert contents == [m.content for m in expected]
        # The store a resume reads holds the same facts.
        assert set(load_facts(state)) == set(new_facts)
    finally:
        discard_reasoning_run_state(state.run_dir)
        discard_reasoning_run_state(old_state.run_dir)


def test_child_starts_before_an_unrelated_slow_qualifier_finishes(tmp_path: Path) -> None:
    graph = _base_graph()
    _text(graph, "slow")
    _text(graph, "a")
    _text(graph, "b", ("a",))
    started: dict[str, float] = {}
    finished: dict[str, float] = {}
    child_started = threading.Event()
    lock = threading.Lock()

    def on_call(qid: str) -> None:
        with lock:
            started[qid] = time.monotonic()
        if qid == "b":
            child_started.set()
        if qid == "slow":
            # The barrier schedule would never get here: b waits for this call to return.
            assert child_started.wait(HANG_S), "b did not start while slow was still running"
        with lock:
            finished[qid] = time.monotonic()

    model = _scripted({}, on_call=on_call)
    state, _case_, facts = _run(tmp_path, graph, model, "early")
    try:
        assert started["b"] < finished["slow"]
        assert set(facts) >= {"slow", "a", "b"}
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_a_failed_judge_stops_new_starts_and_raises(tmp_path: Path) -> None:
    graph = _base_graph()
    _text(graph, "a")
    _text(graph, "b", ("a",))
    case = _case(graph, documents=_documents())
    state = _state(tmp_path / "boom", case)

    class Boom(Exception):
        pass

    def llm(qid: str):
        raise Boom(qid)

    try:
        with pytest.raises(Boom):
            run_qualifier_eval_phase(state, llm=llm, graph=graph, visualization=[_fired_rule()])
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_resume_keeps_judged_facts_and_does_not_rejudge(tmp_path: Path) -> None:
    graph = _base_graph()
    _text(graph, "a")
    _text(graph, "b", ("a",))
    model = _scripted({})
    state, case, first = _run(tmp_path, graph, model, "resume")
    try:
        assert {_qid_of(call) for call in model.calls} == {"a", "b"}
        again = _scripted({})
        run_qualifier_eval_phase(
            state, llm=lambda qid: again, graph=graph, visualization=[_fired_rule()]
        )
        assert again.calls == []
    finally:
        discard_reasoning_run_state(state.run_dir)
