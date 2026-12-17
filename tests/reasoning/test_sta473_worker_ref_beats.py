"""STA-473: worker rule refs carry each rule's own fired beats.

Real data: the STA-457 case B rerun case store and KB. Real producer path:
``complete_worker_result`` -> ``record_worker_event`` -> ``accept_verdicts`` ->
``decide`` -> ``resolve_ref``. No model is called anywhere on this path.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from reasoning.case_reads import case_reads
from reasoning.lead_corrections import accept_verdicts, uncontested_ids
from reasoning.refs import format_ref, SCHEME_RULE
from reasoning.resolve import resolve_ref
from reasoning.run_state import CASE_STORE, ReasoningRunState
from reasoning.seed import load_graph_from_case
from reasoning.worker_log import record_worker_event
from reasoning.worker_return import complete_worker_result, infer_worker_beats, infer_worker_refs

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RERUN = FIXTURES / "caseB_rerun"
KB = FIXTURES / "caseB" / "real" / "kb160701_Graph.graphml"
DX = "lbbb_mi_score_diagnosis"


def _real_case() -> dict[str, Any]:
    case = json.loads((RERUN / "state" / "case.v000167.json").read_text(encoding="utf-8"))
    case = copy.deepcopy(case)
    # the run's own absolute graph path is not on this machine
    case["graph_path"] = str(KB)
    case["graph"] = {**case["graph"], "path": str(KB)}
    return case


def _state(tmp_path: Path, case: dict[str, Any]) -> ReasoningRunState:
    state = ReasoningRunState.load(tmp_path / "run")
    with state.write("seed") as tx:
        tx.replace(CASE_STORE, case)
    return state


def _graph(case: dict[str, Any]):
    graph, err = load_graph_from_case(case)
    assert graph is not None, err
    return graph


def _lead_turn1_ids() -> list[str]:
    for line in (RERUN / "steps" / "lead" / "record.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("kind") == "tool_call" and row.get("name") == "accept_verdicts":
            return list(row["body"]["diagnoses"])
    raise AssertionError("no accept_verdicts call in the lead record")


def _rule_refs(refs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for ref in refs:
        head, _, beats = ref.partition("@")
        if head.startswith("rule:"):
            out[head[len("rule:"):]] = beats
    return out


@pytest.fixture()
def real(tmp_path):
    case = _real_case()
    return _state(tmp_path, case), case, _graph(case)


def test_ac1_real_refs_use_the_rules_own_beats_and_accept_verdicts_accepts(real):
    state, case, graph = real
    result = complete_worker_result(
        state, DX, {"verdict": "present", "reasoning": "score fired"}, graph=graph, worker_id=f"tree:{DX}"
    )
    assert result["beats"] == "2-10"
    refs = _rule_refs(result["refs"])
    assert refs["lbbb_mi_score"] == "5", result["refs"]
    assert refs["lbbb_mi_criterion_2"] == "2-10", result["refs"]

    ids = _lead_turn1_ids()
    assert len(ids) == 37
    for dx in ids:
        wid = f"tree:{dx}"
        record_worker_event(state.run_dir, wid, "started", {"diagnosis": dx})
        payload = complete_worker_result(
            state, dx, {"verdict": "present", "reasoning": "r"}, graph=graph, worker_id=wid
        )
        record_worker_event(state.run_dir, wid, "result", payload)
    allowed = [dx for dx in ids if dx in set(uncontested_ids(state, graph=graph))]
    assert DX in allowed
    out = accept_verdicts(state, allowed, graph=graph)
    assert not out.startswith("Error:"), out
    assert json.loads(out)["accepted"] == allowed


def _compact(ordinals: list[int]) -> str:
    from reasoning.refs import compact_ordinals

    return compact_ordinals(ordinals)


def _set_facts(state: ReasoningRunState) -> None:
    from reasoning.run_state import QUALIFIER_FACTS_STORE

    facts = json.loads((RERUN / "state" / "qualifier_facts.v000167.json").read_text(encoding="utf-8"))
    with state.write("facts") as tx:
        tx.replace(QUALIFIER_FACTS_STORE, facts)


AC2_DX = "suspected_r_c_a_occlusion_in_inferior_mi"
AC2_TRIGGER = "rule_suspected_r_c_a_occlusion_in_inferior_mi"


def _narrow(case: dict[str, Any], dx: str, ordinals: list[int]) -> dict[str, Any]:
    out = copy.deepcopy(case)
    for row in out["candidates"]:
        if row["id"] == dx:
            row["active_ordinals"] = list(ordinals)
    return out


def test_ac2_qualifier_trigger_ref_carries_the_rules_fired_beats(real, tmp_path):
    """The applies qualifier reads a rule fired on 3-4,6,10; the diagnosis beats are 3-6."""
    _state_, case, graph = real
    state = _state(tmp_path / "ac2", _narrow(case, AC2_DX, [3, 4, 5, 6]))
    _set_facts(state)
    assert fired_ordinals_of(case, AC2_TRIGGER) == [3, 4, 6, 10]
    assert infer_worker_beats(state, AC2_DX, graph=graph) == "3-6"
    refs = _rule_refs(infer_worker_refs(state, AC2_DX, graph=graph))
    assert refs[AC2_TRIGGER] == "3-4,6,10"


def test_ac2_trigger_site_alone_uses_the_rules_fired_beats(real, tmp_path):
    """Mask the fired-rule site (status/satisfied) so only the qualifier-trigger site can make the ref."""
    _state_, case, graph = real
    masked = _narrow(case, AC2_DX, [3, 4, 5, 6])
    masked["reads"]["rules"][AC2_TRIGGER].update({"status": "not_fired", "satisfied": False})
    state = _state(tmp_path / "ac2-masked", masked)
    _set_facts(state)
    refs = _rule_refs(infer_worker_refs(state, AC2_DX, graph=graph))
    assert refs[AC2_TRIGGER] == "3-4,6,10"


def fired_ordinals_of(case: dict[str, Any], rule: str) -> list[int]:
    from reasoning.fired_beats import fired_ordinals

    return fired_ordinals(case["reads"]["rules"][rule])


def test_ac3_every_rule_ref_equals_fired_and_is_inside_evaluable(real):
    from reasoning.fired_beats import fired_ordinals

    state, case, graph = real
    rules = case["reads"]["rules"]
    checked = 0
    for dx in _lead_turn1_ids():
        for rule, beats in _rule_refs(infer_worker_refs(state, dx, graph=graph)).items():
            row = rules[rule]
            fired = fired_ordinals(row)
            evaluable = [int(item) for item in row["evaluable_ordinals"]]
            assert set(fired) <= set(evaluable), (dx, rule)
            if fired:
                assert beats == _compact(fired), (dx, rule, beats)
            else:  # a recording-level scalar output: no attributed beat fired
                assert row["outputs"] == {}, (dx, rule)
                assert beats == _compact(evaluable), (dx, rule, beats)
            checked += 1
    assert checked >= 10


def test_fired_ordinals_truthiness_matches_the_engine():
    from reasoning.fired_beats import fired_ordinals

    row = {"outputs": {"1": None, "2": 0.0, "3": False, "4": 3.0, "5": True, "6": float("nan")}}
    assert fired_ordinals(row) == [4, 5, 6]
    assert fired_ordinals({"outputs": {"2": True, "9": True}, "evaluable_ordinals": [2, 3]}) == [2]
    assert fired_ordinals({"outputs": {}, "unattributed_outputs": [True, True]}) == []


def test_ac4_narrower_verdict_still_stamps_the_rules_fired_beats(real):
    state, case, graph = real
    narrowed = copy.deepcopy(case)
    for row in narrowed["candidates"]:
        if row["id"] == DX:
            row["active_ordinals"] = [3, 4, 5, 6]
    state = _state(state.run_dir.parent / "narrow", narrowed)
    result = complete_worker_result(state, DX, {"verdict": "present", "reasoning": "r"}, graph=graph)
    assert result["beats"] == "3-6"
    assert infer_worker_beats(state, DX, graph=graph) == "3-6"
    refs = _rule_refs(result["refs"])
    assert refs["lbbb_mi_criterion_2"] == "2-10"
    assert refs["lbbb_mi_score"] == "5"


def _unattributed_only_case(case: dict[str, Any], graph, rule: str) -> dict[str, Any]:
    """Put the real freezer's row for an id-less output list in the real case."""
    from reasoning.case_reads import _freeze_rules

    meta = case["evaluability"]["rules"][rule]
    visualization = [{"rule_name": rule, "satisfied": True, "value": [True, True, True], "triggered_symptoms": []}]
    frozen = _freeze_rules(graph, visualization, {rule: meta})[rule]
    assert frozen["outputs"] == {} and frozen["unattributed_outputs"] == [True, True, True]
    out = copy.deepcopy(case)
    out["reads"]["rules"][rule] = frozen
    return out


def test_ac5_unattributed_only_rule_is_at_all_and_invents_no_beat(real):
    from reasoning.fired_beats import fired_ordinals

    state, case, graph = real
    rule, dx = "large_st_deviation_score", "large_ischemic_area_at_risk"
    case5 = _unattributed_only_case(case, graph, rule)
    state = _state(state.run_dir.parent / "unattributed", case5)
    assert fired_ordinals(case5["reads"]["rules"][rule]) == []
    refs = infer_worker_refs(state, dx, graph=graph)
    assert f"rule:{rule}@all" in refs
    assert not any(ref.startswith(f"rule:{rule}@") and ref != f"rule:{rule}@all" for ref in refs)
    payload, err = resolve_ref(case5, f"rule:{rule}@all")
    assert err is None, err
    assert payload["output_runs"] == "no beats"
    assert payload["beats"] == "all"
    assert payload["unattributed_outputs"] == [True, True, True]
    shown = json.dumps({"ref": payload["ref"], "beats": payload["beats"], "runs": payload["output_runs"]})
    assert not any(str(n) in shown.replace("rule:" + rule, "") for n in range(0, 11)), shown


def test_ac6_out_of_window_error_names_the_ref_and_its_own_window(real):
    _state_, case, _graph_ = real
    payload, err = resolve_ref(case, "rule:lbbb_mi_score@2")
    assert payload is None
    assert err.startswith("Error: refs: ")
    assert "rule:lbbb_mi_score@2" in err
    assert "evaluable on beat 5 only" in err
    assert "beat 2 is outside it" in err
    assert "0-10" not in err
    assert "all, 5" in err


def test_ac6_accept_verdicts_failure_names_the_diagnosis_first(real):
    state, case, graph = real
    wid = f"tree:{DX}"
    record_worker_event(state.run_dir, wid, "started", {"diagnosis": DX})
    payload = complete_worker_result(state, DX, {"verdict": "present", "reasoning": "r"}, graph=graph, worker_id=wid)
    payload = {**payload, "refs": ["rule:lbbb_mi_score@2-10"]}  # the pre-fix ref
    record_worker_event(state.run_dir, wid, "result", payload)
    out = accept_verdicts(state, [DX], graph=graph)
    assert out.startswith(f"Error: {DX}: refs: "), out
    assert "rule:lbbb_mi_score" in out
