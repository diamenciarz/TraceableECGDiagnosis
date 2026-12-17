"""Live update: only trees whose ledger rows are open after ``apply_live_rerun`` are started."""

from __future__ import annotations

from reasoning import workers as workers_mod
from reasoning.run_scope import save_run_scope
from reasoning.worker_log import load_worker_index
from reasoning.run_state import discard_reasoning_run_state
from tests.reasoning.test_live_update_fixes_rerun import _decided_previous, _open_ids
from tests.reasoning.test_reasoning_workers import _linked_visualization
from tests.reasoning.test_sta182_u7 import _seed


class _FakeWave:
    def __init__(self):
        self.started: list[str] = []
        self.prior_results = {}

    def run_wave(self, diagnoses, *, wave):
        self.started.extend(diagnoses)
        return []


def _run_open(monkeypatch, state, graph):
    fake = _FakeWave()
    monkeypatch.setattr(workers_mod, "_tree_lead_worker", lambda *a, **k: fake)
    outcomes = workers_mod.run_open_workers(state, llm=object(), graph=graph)
    return fake.started, outcomes


def _live_update(tmp_path, *, flipped):
    import reasoning.live_rerun as live

    previous, graph, _rows = _decided_previous(tmp_path)
    viz = _linked_visualization()
    if flipped:
        for row in viz:
            if row.get("rule_name") == "cond_rule":
                row["value"] = [True] * 3
                row["satisfied"] = True
                for trace in row.get("triggered_symptoms") or []:
                    trace["value"] = [160.0] * 3
    current, _ = _seed(tmp_path, "run_b", visualization=viz)
    save_run_scope(current.run_dir, {"rerun": True, "previous_run_id": "run_a", "covered_ranges": []})
    changes = live.apply_live_rerun(current, previous, llm=None, graph=graph, previous_run_id="run_a")
    return previous, current, graph, changes


def test_no_change_live_update_starts_no_tree_and_writes_no_tree_work(tmp_path, monkeypatch):
    previous, current, graph, changes = _live_update(tmp_path, flipped=False)
    try:
        assert changes["diagnoses"] == [] and _open_ids(current) == []
        started, outcomes = _run_open(monkeypatch, current, graph)
        assert started == [] and outcomes == []
        assert load_worker_index(current.run_dir).get("workers") == []
    finally:
        discard_reasoning_run_state(previous.run_dir)
        discard_reasoning_run_state(current.run_dir)


def test_changed_rule_starts_only_the_reopened_trees(tmp_path, monkeypatch):
    previous, current, graph, changes = _live_update(tmp_path, flipped=True)
    try:
        reopened = sorted(changes["diagnoses"])
        assert 0 < len(reopened) < 6 and _open_ids(current) == reopened
        started, outcomes = _run_open(monkeypatch, current, graph)
        assert sorted(started) == reopened
        assert sorted(o.diagnosis for o in outcomes) == [d for d in reopened if d not in started]
        indexed = {str(r.get("diagnosis") or r.get("id")) for r in load_worker_index(current.run_dir).get("workers") or []}
        assert indexed <= set(reopened)
    finally:
        discard_reasoning_run_state(previous.run_dir)
        discard_reasoning_run_state(current.run_dir)


def test_initial_run_still_starts_every_tree(tmp_path, monkeypatch):
    current, graph = _seed(tmp_path, "run_init")  # no changes_since_last_run: not a live update
    try:
        started, outcomes = _run_open(monkeypatch, current, graph)
        assert len(started) + len(outcomes) == 6
    finally:
        discard_reasoning_run_state(current.run_dir)


def test_closed_tree_hosting_a_changed_qualifier_is_reopened_and_gets_a_worker(tmp_path, monkeypatch):
    """``rerun_extra`` reopens a qualifier's target nodes (here an ECG input, no tree); the Diagnosis
    tree whose ``tree_qualifier_ids`` hold the qualifier must still be reopened and started."""
    import reasoning.live_rerun as live
    import reasoning.mapped_context as mc
    from reasoning.tree_overrides import tree_qualifier_ids
    from tests.reasoning.test_reasoning_workers import RHYTHM_ID

    previous, graph, _rows = _decided_previous(tmp_path)
    graph.add_node("q_pr_context", type="Qualifier", targets=["pr_interval"])
    current, _ = _seed(tmp_path, "run_b", visualization=_linked_visualization())
    save_run_scope(current.run_dir, {"rerun": True, "previous_run_id": "run_a", "covered_ranges": []})
    case = current.read().payload("case")
    assert tree_qualifier_ids(graph, RHYTHM_ID, case=case) == ["q_pr_context"]
    monkeypatch.setattr(mc, "mapped_context_only", lambda _src: True)
    monkeypatch.setattr(mc, "assign_routing", lambda *a, **k: None)
    monkeypatch.setattr(
        mc,
        "rerun_extra",
        lambda *a, **k: {"diagnoses": ["pr_interval"], "qualifiers": ["q_pr_context"], "reasons": ["q_pr_context: qualifier items changed"]},
    )
    try:
        changes = live.apply_live_rerun(current, previous, llm=None, graph=graph, previous_run_id="run_a")
        assert RHYTHM_ID in changes["diagnoses"]
        assert sorted(set(_open_ids(current)) - {"pr_interval"}) == [RHYTHM_ID]  # untouched trees stay closed
        started, outcomes = _run_open(monkeypatch, current, graph)
        assert started == [RHYTHM_ID] or [o.diagnosis for o in outcomes] == [RHYTHM_ID]
        assert len(started) + len(outcomes) == 1
    finally:
        discard_reasoning_run_state(previous.run_dir)
        discard_reasoning_run_state(current.run_dir)
