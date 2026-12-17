"""STA-471: each condition judge's one prompt carries the findings of its targets.

Real KB (case B, 160701), real frozen case from the STA-457 rerun, the real
producer path (``judge_messages`` / ``judge_qualifier``). Only the provider is
scripted.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest
from langchain_core.messages import AIMessage

from kb.qualifier_context import incoming_math_tree
from reasoning.case_reads import case_reads
from reasoning.qualifier_eval import qualifier_targets
from reasoning.qualifier_judge import judge_messages, judge_qualifier, validate_answer
from tests.reasoning.test_caseB_qualifier_judge import _answer, _judge
from tests.reasoning.test_qualifier_eval import _state

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
QUALIFIERS = ["reciprocal_st_context", "stemi_context_caveat"]


@pytest.fixture(scope="module")
def graph() -> nx.DiGraph:
    return nx.read_graphml(FIXTURES / "caseB" / "real" / "kb160701_Graph.graphml")


@pytest.fixture(scope="module")
def case() -> dict:
    return json.loads((FIXTURES / "caseB_rerun" / "state" / "case.v000167.json").read_text(encoding="utf-8"))


def _prompt(case: dict, graph: nx.DiGraph, qid: str, agent: str) -> tuple[str, set[str]]:
    messages, ids = judge_messages(case, graph, qid, agent_name=agent)
    return "\n".join(str(m.content) for m in messages), ids


def _target_rules(case: dict, graph: nx.DiGraph, qid: str) -> set[str]:
    rules = case_reads(case).get("rules") or {}
    return {
        node
        for target in qualifier_targets(graph, qid)
        for node in incoming_math_tree(graph, target)
        if graph.nodes[node].get("type") == "Rule" and node in rules
    }


@pytest.mark.parametrize("agent", ["V9", "V10"])
@pytest.mark.parametrize("qid", QUALIFIERS)
def test_prompt_carries_findings_of_target_rules_and_features(case, graph, qid, agent) -> None:
    rules = _target_rules(case, graph, qid)
    assert rules, "the real KB must give these qualifiers target rules"
    prompt, ids = _prompt(case, graph, qid, agent)
    assert "Signal findings" in prompt
    for rule in sorted(rules):
        assert f"rule:{rule}@" in prompt, f"{qid}: findings of rule {rule} are not in the prompt"
    rule_ids = {i for i in ids if i.startswith("rule:")}
    feature_ids = {i for i in ids if i.startswith("feature:")}
    assert {i.split(":", 1)[1].split("@")[0] for i in rule_ids} >= rules
    assert feature_ids, f"{qid}: no feature findings in the prompt"
    # every id in the prompt's findings is accepted as evidence, and every one is printed in the prompt
    for ident in sorted(rule_ids | feature_ids):
        assert ident in prompt
        reply = _answer("applies", "Read it.", [ident])
        answer, error = validate_answer(reply, ids)
        assert answer is not None, error
    assert "ECG measurements and rule results are not part of it" not in prompt
    assert "no ECG finding" in prompt.lower() or "missing ecg finding" in prompt.lower()


@pytest.mark.parametrize("qid", QUALIFIERS)
def test_non_feature_rule_input_does_not_break_prompt(case, graph, qid) -> None:
    case = json.loads(json.dumps(case))
    rules = case_reads(case).get("rules") or {}
    for name in _target_rules(case, graph, qid):
        per_beat = rules[name].setdefault("inputs_per_beat", {})
        for beat in list(per_beat) or ["0"]:
            per_beat.setdefault(beat, {})["lbbb_mi_score"] = 1.0
    prompt, ids = _prompt(case, graph, qid, "V9")
    assert "Signal findings" in prompt
    assert "feature:lbbb_mi_score" not in prompt
    assert any(i.startswith("feature:") for i in ids), "real features must still be listed"
    assert any(i.startswith("rule:") for i in ids)


@pytest.mark.parametrize("qid", QUALIFIERS)
def test_one_forced_call_per_judge_with_findings(tmp_path, case, graph, qid) -> None:
    state = _state(tmp_path, case)
    prompt, ids = _prompt(case, graph, qid, "V9")
    evidence = sorted(i for i in ids if i.startswith("rule:"))[:1]
    model = _judge(lambda _m: _answer("applies", "Rule fired.", evidence))
    fact = judge_qualifier(state, qid, llm=model, graph=graph)
    assert len(model.calls) == 1
    assert model.bound == [["return_condition"]]
    assert not fact.get("failed")
    assert fact["reads"] == evidence
    sent = "\n".join(str(m.content) for m in model.calls[0])
    assert "Signal findings" in sent and evidence[0] in sent
