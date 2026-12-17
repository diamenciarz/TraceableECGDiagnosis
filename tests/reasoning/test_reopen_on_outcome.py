"""Live update reopens a diagnosis tree only when one of its rule outcomes changed."""

from __future__ import annotations

import copy

import networkx as nx

from reasoning.rerun import diff_math_nodes
from reasoning.run_scope import diagnoses_touched_by_math_diff, math_outcome_changed

DX_A, DX_B, DX_C = "dx_a", "dx_b", "dx_c"


def _graph() -> nx.DiGraph:
    g = nx.DiGraph()
    for name, kind in [
        (DX_A, "Diagnosis"), (DX_B, "Diagnosis"), (DX_C, "Diagnosis"),
        ("rule_a", "Rule"), ("rule_b", "Rule"), ("rule_inner", "Rule"), ("rule_c", "Rule"),
        ("feat_a", "ECG"), ("feat_b", "ECG"), ("feat_c", "ECG"),
    ]:
        g.add_node(name, type=kind)
    g.add_edge("feat_a", "rule_a")
    g.add_edge("rule_a", DX_A, relationship="results_in")
    g.add_edge("feat_b", "rule_inner")
    g.add_edge("rule_inner", "rule_b")
    g.add_edge("rule_b", DX_B, relationship="results_in")
    g.add_edge("feat_c", "rule_c")
    g.add_edge("rule_c", DX_C, relationship="results_in")
    return g


def _snap() -> dict:
    rule = lambda sat: {"satisfied": sat, "outputs": {"1": True, "2": False}, "recording_output": None}
    return {
        "rule_a": rule(True), "rule_b": rule(False), "rule_inner": rule(True), "rule_c": rule(False),
        DX_A: {"math_status": "present", "active_ordinals": [1]},
        DX_B: {"math_status": "absent", "active_ordinals": []},
        DX_C: {"math_status": "absent", "active_ordinals": []},
        "feat_a": {"values": {"1": 100.0, "2": 90.0}},
        "feat_b": {"values": {"1": 50.0}},
        "feat_c": {"values": {"1": 7.0}},
    }


def _case() -> dict:
    pairs = [("rule_a", "feat_a", DX_A), ("rule_inner", "feat_b", ""), ("rule_b", "rule_inner", DX_B), ("rule_c", "feat_c", DX_C)]
    return {
        "reads": {
            "rules": {r: {"formula": f, "diagnoses": [d] if d else []} for r, f, d in pairs},
            "features": {f: {"id": f} for f in ("feat_a", "feat_b", "feat_c")},
        },
        "candidates": [{"id": d, "rules": [r]} for d, r in [(DX_A, "rule_a"), (DX_B, "rule_b"), (DX_C, "rule_c")]],
    }


def _touched(before: dict, after: dict) -> list[str]:
    changed = diff_math_nodes(before, after)
    return sorted(
        diagnoses_touched_by_math_diff(changed, case=_case(), graph=_graph(), outcomes_only=True)
    )


def test_value_only_move_reopens_nothing_but_display_diff_lists_it():
    before, after = _snap(), _snap()
    after["feat_a"]["values"] = {"2": 91.5, "3": 80.0}  # beats enter/leave, shared beat moves
    after["rule_a"]["outputs"] = {"2": False, "3": True}  # window shift, no shared-beat flip
    assert _touched(before, after) == []
    listed = {row["node"] for row in diff_math_nodes(before, after)}
    assert "feat_a" in listed
    # legacy (display/other callers) behaviour is unchanged
    assert DX_A in diagnoses_touched_by_math_diff(
        diff_math_nodes(before, after), case=_case(), graph=_graph()
    )


def test_rule_satisfied_flip_reopens_dependents_including_transitive():
    before, after = _snap(), _snap()
    after["rule_inner"]["satisfied"] = False  # feeds rule_b, which results in dx_b
    assert _touched(before, after) == [DX_B]
    after = _snap()
    after["rule_a"]["satisfied"] = False
    assert _touched(before, after) == [DX_A]


def test_per_beat_boolean_flip_with_same_satisfied_reopens():
    before, after = _snap(), _snap()
    after["rule_c"]["outputs"] = {"1": False, "2": True}
    assert _touched(before, after) == [DX_C]


def test_math_status_flip_reopens():
    before, after = _snap(), _snap()
    after[DX_B]["math_status"] = "undetermined"
    assert _touched(before, after) == [DX_B]


def test_recording_output_flip_reopens():
    before, after = _snap(), _snap()
    after["rule_a"]["recording_output"] = True
    assert _touched(before, after) == [DX_A]


def test_new_or_removed_rule_reopens():
    before, after = _snap(), _snap()
    del after["rule_c"]
    assert _touched(before, after) == [DX_C]
    before, after = _snap(), _snap()
    del before["rule_a"]
    assert _touched(before, after) == [DX_A]


def test_feature_present_vs_missing_reopens_only_its_dependents():
    before, after = _snap(), _snap()
    after["feat_c"]["values"] = {}
    assert _touched(before, after) == [DX_C]
    assert math_outcome_changed({"node": "feat_c", "before": before["feat_c"], "after": None})
    assert not math_outcome_changed(
        {"node": "feat_c", "before": {"values": {"1": 1.0}}, "after": {"values": {"1": 2.0}}}
    )


def test_cached_snapshots_are_not_mutated():
    before = _snap()
    keep = copy.deepcopy(before)
    _touched(before, _snap())
    assert before == keep


def test_live_rerun_with_only_a_value_move_opens_no_tree(tmp_path):
    from reasoning.freeze import save_frozen
    from reasoning.live_rerun import apply_live_rerun
    from reasoning.run_scope import save_run_scope
    from reasoning.run_state import CASE_STORE, LEDGER_STORE, discard_reasoning_run_state
    from tests.reasoning.test_reasoning_workers import _linked_visualization, _returning_model
    from tests.reasoning.test_sta182_u7 import _seed

    previous, graph = _seed(tmp_path, "run_a")
    save_frozen(
        previous,
        {"frozen": True, "case": previous.read().payload(CASE_STORE),
         "ledger": previous.read().payload(LEDGER_STORE), "facts": {}, "overrides": {}},
    )
    moved = _linked_visualization()
    for row in moved:
        for trace in row.get("triggered_symptoms") or []:
            if isinstance(trace.get("value"), list):
                trace["value"] = [float(v) + 0.01 if isinstance(v, (int, float)) and not isinstance(v, bool) else v
                                  for v in trace["value"]]
    current, _ = _seed(tmp_path, "run_b", visualization=moved)
    save_run_scope(current.run_dir, {"rerun": True, "previous_run_id": "run_a", "covered_ranges": []})
    try:
        changes = apply_live_rerun(current, previous, llm=_returning_model("x"), graph=graph)
        assert changes["diagnoses"] == []
    finally:
        discard_reasoning_run_state(previous.run_dir)
        discard_reasoning_run_state(current.run_dir)


# ---- three hops under a diagnosis (suspected_rca_occlusion <- ... <- st_elevation_*_threshold) ----

DX_DEEP = "dx_deep"


def _deep_graph() -> nx.DiGraph:
    """leaf rule -> mid rule -> parent rule (OR true by another branch) -> diagnosis: three rule hops."""
    g = nx.DiGraph()
    for name, kind in [
        (DX_DEEP, "Diagnosis"), ("parent_or", "Rule"), ("mid_rule", "Rule"), ("leaf_threshold", "Rule"),
        ("leaf_feat", "ECG"), ("other_feat", "ECG"),
    ]:
        g.add_node(name, type=kind)
    g.add_edge("leaf_feat", "leaf_threshold")
    g.add_edge("leaf_threshold", "mid_rule")
    g.add_edge("mid_rule", "parent_or")
    g.add_edge("other_feat", "parent_or")
    g.add_edge("parent_or", DX_DEEP, relationship="results_in")
    return g


def _leaf_flip() -> list[dict]:
    rule = lambda sat: {"satisfied": sat, "outputs": {"1": sat}, "recording_output": None}
    return diff_math_nodes({"leaf_threshold": rule(True)}, {"leaf_threshold": rule(False)})


def test_three_hop_leaf_flip_is_missed_without_a_graph_and_found_with_one():
    case = {"candidates": [{"id": DX_DEEP, "rules": ["parent_or"]}]}
    changed = _leaf_flip()
    assert diagnoses_touched_by_math_diff(changed, case=case, graph=None, outcomes_only=True) == []
    assert diagnoses_touched_by_math_diff(changed, case=case, graph=_deep_graph(), outcomes_only=True) == [DX_DEEP]


def test_live_call_without_a_graph_reopens_a_three_hop_dependent(tmp_path, monkeypatch):
    """The live caller passes graph=None; the touches must still walk the inner rules."""
    import reasoning.live_rerun as live
    import reasoning.seed as seed
    from reasoning.freeze import save_frozen
    from reasoning.run_scope import save_run_scope
    from reasoning.run_state import CASE_STORE, LEDGER_STORE, discard_reasoning_run_state
    from tests.reasoning.test_reasoning_workers import ISCHAEMIA_ID
    from tests.reasoning.test_sta182_u7 import _seed

    previous, _graph_unused = _seed(tmp_path, "run_a")
    save_frozen(
        previous,
        {"frozen": True, "case": previous.read().payload(CASE_STORE),
         "ledger": previous.read().payload(LEDGER_STORE), "facts": {}, "overrides": {}},
    )
    current, _ = _seed(tmp_path, "run_b")
    save_run_scope(current.run_dir, {"rerun": True, "previous_run_id": "run_a", "covered_ranges": []})

    deep = nx.DiGraph()
    for name, kind in [(ISCHAEMIA_ID, "Diagnosis"), ("parent_or", "Rule"), ("mid_rule", "Rule"),
                       ("leaf_threshold", "Rule"), ("leaf_feat", "ECG")]:
        deep.add_node(name, type=kind)
    deep.add_edge("leaf_feat", "leaf_threshold")
    deep.add_edge("leaf_threshold", "mid_rule")
    deep.add_edge("mid_rule", "parent_or")
    deep.add_edge("parent_or", ISCHAEMIA_ID, relationship="results_in")
    monkeypatch.setattr(seed, "load_graph_from_case", lambda case, **kw: (deep, None))
    monkeypatch.setattr(live, "diff_math_nodes", lambda before, after: _leaf_flip())
    try:
        changes = live.apply_live_rerun(current, previous, llm=None, graph=None)
        assert ISCHAEMIA_ID in changes["diagnoses"]
    finally:
        discard_reasoning_run_state(previous.run_dir)
        discard_reasoning_run_state(current.run_dir)
