"""STA-155 / R1: qualifier condition evaluation during pre-close."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from reasoning.preclose import STATUS_OPEN, STATUS_PRESENT, preclose_uncontested_rows
from reasoning.qualifier_eval import (
    IDLE_QUALIFIER_REASON,
    SOURCE_CODE,
    SOURCE_JUDGED,
    IdleQualifierEvalModel,
    boolean_facts,
    pending_text_for_diagnosis,
    run_qualifier_eval_phase,
    text_qualifiers_in_scope,
)
from reasoning.qualifiers import AGENT_QUALIFIER_FIELDS, active_qualifiers_for
from reasoning.read_tools import inspect_diagnosis
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState, discard_reasoning_run_state

DX = "Right_Bundle_Branch_Block"
RULE = "rbbb_rule"
FEATURE = "qrs_duration_lead_V1"
Q_ALWAYS = "q_always"
Q_TRIGGERED = "q_triggered"
Q_TEXT = "q_habitus"
Q_PARENT = "q_paced_note"
Q_CHILD = "q_paced_st"
Q_ORPHAN = "q_orphan"
Q_CHAIN_RULE = "q_chain_rule_note"
CHAIN_RULE = "chain_support_rule"
CHAIN_FEATURE = "st_segment_lead_V2"
STRAY = "stray_ecg"


def _beats(n: int = 3) -> list[dict]:
    return [
        {"ordinal": i, "r_peak_sample": 100 * (i + 1), "time_s": (i + 1) * 0.2}
        for i in range(n)
    ]


def _fired_rule(*, n: int = 3) -> dict:
    return {
        "rule_name": RULE,
        "satisfied": True,
        "resulting_diagnoses": [DX],
        "value": [True] * n,
        "beat_ids": list(range(n)),
        "formula": f"{FEATURE} >= 120",
        "triggered_symptoms": [
            {
                "node_name": FEATURE,
                "value": [140.0] * n,
                "beat_ids": list(range(n)),
                "components": [],
            }
        ],
    }


def _base_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node(DX, type="Diagnosis")
    graph.add_node(FEATURE, type="ECG")
    graph.add_node(RULE, type="Rule", formula=f"{FEATURE} >= 120")
    graph.add_edge(FEATURE, RULE, relationship="triggers")
    graph.add_edge(RULE, DX, relationship="results_in")
    return graph


def _add_always(graph: nx.DiGraph) -> None:
    graph.add_node(
        Q_ALWAYS,
        type="Qualifier",
        activation="always",
        text="rate-related aberrancy can mimic RBBB",
    )
    graph.add_edge(Q_ALWAYS, DX, relationship="qualifies")


def _add_triggered(graph: nx.DiGraph) -> None:
    graph.add_node(
        Q_TRIGGERED,
        type="Qualifier",
        activation="triggered",
        text="wide QRS from the fired rule",
        effect={"kind": "interpret", "how": "read the QRS in light of the rule"},
        condition={"type": "boolean", "trigger": [RULE]},
        targets=[DX],
    )
    graph.add_edge(RULE, Q_TRIGGERED, relationship="triggers")
    graph.add_edge(Q_TRIGGERED, DX, relationship="qualifies")


def _add_text(graph: nx.DiGraph, qid: str = Q_TEXT, *, text: str = "Context names obesity.") -> None:
    graph.add_node(
        qid,
        type="Qualifier",
        text="Body habitus changes voltage.",
        targets=[DX],
        effect={"kind": "interpret", "how": "treat low voltage as expected"},
        condition={"type": "text", "text": text},
    )
    graph.add_edge(qid, DX, relationship="qualifies")


def _add_orphan_text(graph: nx.DiGraph) -> None:
    graph.add_node(STRAY, type="ECG")
    graph.add_node(
        Q_ORPHAN,
        type="Qualifier",
        text="Orphan comment.",
        targets=[STRAY],
        effect={"kind": "interpret", "how": "ignore"},
        condition={"type": "text", "text": "A note that is not on this tree."},
    )
    graph.add_edge(Q_ORPHAN, STRAY, relationship="qualifies")


def _add_chain_rule_text_qualifier(graph: nx.DiGraph) -> None:
    """Chain Rule is on the diagnosis reads but not a direct results_in predecessor."""
    graph.add_node(CHAIN_FEATURE, type="ECG")
    graph.add_node(CHAIN_RULE, type="Rule", formula=f"{CHAIN_FEATURE} >= 1")
    graph.add_edge(CHAIN_FEATURE, CHAIN_RULE, relationship="triggers")
    graph.add_node(
        Q_CHAIN_RULE,
        type="Qualifier",
        text="ST context for the chain rule.",
        targets=[CHAIN_RULE],
        effect={"kind": "interpret", "how": "read ST with chain context"},
        condition={"type": "text", "text": "Context mentions ST elevation."},
    )
    graph.add_edge(Q_CHAIN_RULE, CHAIN_RULE, relationship="qualifies")


def _case_with_chain_rule(graph: nx.DiGraph, *, documents: list[dict] | None = None) -> dict:
    case = _case(graph, documents=documents)
    for row in case.get("candidates") or []:
        if isinstance(row, dict) and row.get("id") == DX:
            rules = list(row.get("rules") or [])
            if CHAIN_RULE not in rules:
                rules.append(CHAIN_RULE)
            row["rules"] = rules
    reads = case.get("reads") or {}
    dx_reads = (reads.get("diagnoses") or {}).get(DX)
    if isinstance(dx_reads, dict):
        rules = list(dx_reads.get("rules") or [])
        if CHAIN_RULE not in rules:
            rules.append(CHAIN_RULE)
        dx_reads["rules"] = rules
        dx_reads.setdefault("chain", []).append(
            {
                "id": CHAIN_RULE,
                "type": "Rule",
                "via": "results_in",
                "ref": f"rule:{CHAIN_RULE}",
            }
        )
    return case


def _add_parent_child(graph: nx.DiGraph, *, child_boolean: bool = True) -> None:
    graph.add_node(
        Q_PARENT,
        type="Qualifier",
        text="Paced rhythm note.",
        targets=[DX],
        effect={"kind": "interpret", "how": "expect pacing artefacts"},
        condition={"type": "text", "text": "Context names a pacemaker."},
    )
    graph.add_edge(Q_PARENT, DX, relationship="qualifies")
    if child_boolean:
        graph.add_node(
            Q_CHILD,
            type="Qualifier",
            activation="triggered",
            text="Pacing disables the ST read.",
            targets=[DX],
            effect={"kind": "disable_dx", "how": "do not call STEMI from ST"},
            condition={"type": "boolean", "trigger": [Q_PARENT]},
        )
    else:
        graph.add_node(
            Q_CHILD,
            type="Qualifier",
            text="Pacing follow-on.",
            targets=[DX],
            effect={"kind": "interpret", "how": "mention pacing on the report"},
            condition={"type": "text", "text": "The parent pacing note applies."},
        )
    graph.add_edge(Q_PARENT, Q_CHILD, relationship="triggers")
    graph.add_edge(Q_CHILD, DX, relationship="qualifies")


def _documents() -> list[dict]:
    return [
        {
            "name": "referral_note",
            "link": "referral_note.txt",
            "text": "Pacemaker in situ.\n\nPossible pericardial efusion.",
        }
    ]


def _case(graph: nx.DiGraph, *, documents: list[dict] | None = None) -> dict:
    visualization = [_fired_rule()]
    beats = _beats(3)
    if documents is None:
        documents = _documents()
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=beats,
        documents=documents,
        signal_id="uploaded:demo/qualifier-eval",
    )
    return attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=beats,
        documents=documents,
    )


def _state(tmp_path: Path, case: dict) -> ReasoningRunState:
    state = ReasoningRunState.load(tmp_path / "qe")
    with state.write("seed") as tx:
        tx.replace(CASE_STORE, case)
    return state


def _loads(result: str) -> dict:
    assert not str(result).startswith("Error:"), result
    payload = json.loads(result)
    assert isinstance(payload, dict)
    return payload


def _inspect_qualifiers(case: dict, diagnosis: str = DX) -> list[dict]:
    payload = _loads(inspect_diagnosis(case, [diagnosis]))
    return list((payload["diagnoses"][0].get("qualifiers") or []))


def _factory(called: list[str], *, applies: bool = True, reason: str = IDLE_QUALIFIER_REASON):
    def make(qid: str) -> IdleQualifierEvalModel:
        called.append(qid)
        return IdleQualifierEvalModel(applies=applies, reason=reason, evidence=["doc:referral_note"])

    return make


def test_boolean_triggers_are_evaluated_by_code_with_no_call(tmp_path: Path):
    graph = _base_graph()
    _add_triggered(graph)
    case = _case(graph)
    called: list[str] = []
    state = _state(tmp_path, case)
    try:
        facts = run_qualifier_eval_phase(
            state,
            llm=_factory(called),
            graph=graph,
            visualization=[_fired_rule()],
        )
        row = facts[Q_TRIGGERED]
        assert row["applies"] is True
        assert row["source"] == SOURCE_CODE
        assert RULE in row["reads"]
        assert called == []
        code_only = boolean_facts(case, graph, visualization=[_fired_rule()])
        assert code_only[Q_TRIGGERED]["applies"] is True
        assert code_only[Q_TRIGGERED]["source"] == SOURCE_CODE
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_only_in_scope_text_qualifiers_start_evaluators(tmp_path: Path):
    graph = _base_graph()
    _add_text(graph)
    _add_orphan_text(graph)
    _add_always(graph)
    case = _case(graph)
    assert text_qualifiers_in_scope(case, graph) == [Q_TEXT]
    called: list[str] = []
    state = _state(tmp_path, case)
    try:
        facts = run_qualifier_eval_phase(
            state,
            llm=_factory(called),
            graph=graph,
            visualization=[_fired_rule()],
        )
        assert called == [Q_TEXT]
        assert Q_ORPHAN not in facts
        assert facts[Q_ALWAYS]["applies"] is True
        assert facts[Q_ALWAYS]["source"] == SOURCE_CODE
        assert facts[Q_TEXT]["source"] == SOURCE_JUDGED
        assert facts[Q_TEXT]["applies"] is True
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_child_skips_evaluator_when_text_parent_is_false(tmp_path: Path):
    graph = _base_graph()
    _add_parent_child(graph, child_boolean=False)
    case = _case(graph)
    called: list[str] = []
    state = _state(tmp_path, case)
    try:
        facts = run_qualifier_eval_phase(
            state,
            llm=_factory(called, applies=False, reason="No pacing on this case."),
            graph=graph,
            visualization=[_fired_rule()],
        )
        assert called == [Q_PARENT]
        assert facts[Q_PARENT]["applies"] is False
        assert facts[Q_CHILD]["applies"] is False
        assert facts[Q_CHILD]["source"] == SOURCE_CODE
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_boolean_child_fires_once_text_parent_applies(tmp_path: Path):
    graph = _base_graph()
    _add_parent_child(graph, child_boolean=True)
    case = _case(graph)
    called: list[str] = []
    state = _state(tmp_path, case)
    try:
        facts = run_qualifier_eval_phase(
            state,
            llm=_factory(called, applies=True, reason="Referral names a pacemaker."),
            graph=graph,
            visualization=[_fired_rule()],
        )
        assert called == [Q_PARENT]
        assert facts[Q_PARENT]["applies"] is True
        assert facts[Q_PARENT]["source"] == SOURCE_JUDGED
        assert facts[Q_CHILD]["applies"] is True
        assert facts[Q_CHILD]["source"] == SOURCE_CODE
        assert Q_PARENT in facts[Q_CHILD]["reads"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_legacy_always_and_triggered_still_work(tmp_path: Path):
    graph = _base_graph()
    _add_always(graph)
    _add_triggered(graph)
    case = _case(graph)
    called: list[str] = []
    state = _state(tmp_path, case)
    try:
        facts = run_qualifier_eval_phase(
            state,
            llm=_factory(called),
            graph=graph,
            visualization=[_fired_rule()],
        )
        assert called == []
        assert facts[Q_ALWAYS]["applies"] is True
        assert facts[Q_ALWAYS]["source"] == SOURCE_CODE
        assert facts[Q_TRIGGERED]["applies"] is True
        assert facts[Q_TRIGGERED]["source"] == SOURCE_CODE
        listed = _inspect_qualifiers(state.read().payload(CASE_STORE))
        ids = [item["id"] for item in listed]
        assert Q_ALWAYS in ids
        assert Q_TRIGGERED in ids
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_inspect_and_active_rows_include_k3_fields_and_fact():
    graph = _base_graph()
    _add_triggered(graph)
    _add_text(graph)
    case = _case(graph)
    case["qualifier_facts"] = {
        Q_TRIGGERED: {
            "qualifier": Q_TRIGGERED,
            "applies": True,
            "source": SOURCE_CODE,
            "reason": "The QRS rule fired.",
            "targets": [DX],
            "reads": [RULE],
            "passages": [],
        },
        Q_TEXT: {
            "qualifier": Q_TEXT,
            "applies": True,
            "source": SOURCE_JUDGED,
            "reason": "Referral names obesity.",
            "targets": [DX],
            "reads": [],
            "passages": [],
        },
    }
    listed = _inspect_qualifiers(case)
    by_id = {item["id"]: item for item in listed}
    triggered = by_id[Q_TRIGGERED]
    text_row = by_id[Q_TEXT]
    for row in (triggered, text_row):
        assert "active" not in row
        assert set(row) <= set(AGENT_QUALIFIER_FIELDS)
        assert row["targets"] == [DX]
        assert row["effect"]["kind"]
        assert row["effect"]["how"]
        assert row["applies"] is True
        assert row["reason"]
        assert row["source"] in {SOURCE_CODE, SOURCE_JUDGED}
    assert triggered["condition"]["type"] == "boolean"
    assert RULE in triggered["condition"]["trigger"]
    assert text_row["condition"] == {"type": "text", "text": "Context names obesity."}
    active = active_qualifiers_for(case, DX, graph=graph, visualization=[_fired_rule()])
    active_by_id = {item["id"]: item for item in active}
    assert Q_TRIGGERED in active_by_id
    assert active_by_id[Q_TRIGGERED]["condition"]["type"] == "boolean"
    assert active_by_id[Q_TRIGGERED]["applies"] is True
    assert active_by_id[Q_TRIGGERED]["source"] == SOURCE_CODE
    assert "active" not in active_by_id[Q_TRIGGERED]


def test_needs_judgement_keeps_preclose_open_until_fact_is_judged():
    graph = _base_graph()
    _add_text(graph)
    visualization = [_fired_rule()]
    beats = _beats(3)
    case = build_case_store(graph, visualization=visualization, beats=beats)
    seeded = preclose_uncontested_rows(case, graph=graph, visualization=visualization)
    assert seeded["rows"][DX]["status"] == STATUS_OPEN
    case["qualifier_facts"] = {
        Q_TEXT: {
            "qualifier": Q_TEXT,
            "applies": True,
            "source": SOURCE_JUDGED,
            "reason": "Referral names obesity.",
            "targets": [DX],
            "reads": [],
            "passages": [],
        }
    }
    applying = preclose_uncontested_rows(case, graph=graph, visualization=visualization)
    assert applying["rows"][DX]["status"] == STATUS_OPEN
    case["qualifier_facts"] = {
        Q_TEXT: {
            "qualifier": Q_TEXT,
            "applies": False,
            "source": SOURCE_JUDGED,
            "reason": "No habitus mention.",
            "targets": [DX],
            "reads": [],
            "passages": [],
        }
    }
    judged_false = preclose_uncontested_rows(case, graph=graph, visualization=visualization)
    assert judged_false["rows"][DX]["status"] == STATUS_PRESENT


def test_needs_judgement_stays_open_through_eval_until_false(tmp_path: Path):
    graph = _base_graph()
    _add_text(graph)
    case = _case(graph)
    state = _state(tmp_path, case)
    try:
        run_qualifier_eval_phase(
            state,
            llm=_factory([], applies=False, reason="No habitus mention."),
            graph=graph,
            visualization=[_fired_rule()],
        )
        ledger = state.read().payload(LEDGER_STORE)
        assert ledger["rows"][DX]["status"] == STATUS_PRESENT
        listed = _inspect_qualifiers(state.read().payload(CASE_STORE))
        assert Q_TEXT not in [item["id"] for item in listed]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_chain_rule_text_qualifier_is_in_scope_and_clears_pending(tmp_path: Path):
    graph = _base_graph()
    _add_chain_rule_text_qualifier(graph)
    case = _case_with_chain_rule(graph)
    assert Q_CHAIN_RULE in text_qualifiers_in_scope(case, graph)
    assert pending_text_for_diagnosis(graph, case, DX, {}) == [Q_CHAIN_RULE]
    called: list[str] = []
    state = _state(tmp_path, case)
    try:
        facts = run_qualifier_eval_phase(
            state,
            llm=_factory(called),
            graph=graph,
            visualization=[_fired_rule()],
        )
        assert called == [Q_CHAIN_RULE]
        assert facts[Q_CHAIN_RULE]["source"] == SOURCE_JUDGED
        assert pending_text_for_diagnosis(graph, case, DX, facts) == []
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_pending_text_without_facts_is_subset_of_text_qualifiers_in_scope():
    graph = _base_graph()
    _add_text(graph)
    _add_chain_rule_text_qualifier(graph)
    _add_orphan_text(graph)
    case = _case_with_chain_rule(graph)
    scoped = set(text_qualifiers_in_scope(case, graph))
    pending = set(pending_text_for_diagnosis(graph, case, DX, {}))
    assert pending <= scoped
