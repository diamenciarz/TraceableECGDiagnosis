"""A live update must not see every tree's routed items as changed.

Case B with the admission letter (4 Dec 2026): the signal-check math rerun rebuilt the case
without the mapped-context keys, and condition-judge saves could write back a case read before
the routing was restored. The next live update then compared a case with no ``item_routing``
against one with routing, reopened every tree, and the lead looped.
"""

from __future__ import annotations

from pathlib import Path

from reasoning.qualifier_eval import save_facts
from reasoning.rerun import MAPPED_CONTEXT_CASE_KEYS, bind_rerun_window, rerun_math
from reasoning.run_overrides import load_overrides
from reasoning.run_state import CASE_STORE
from reasoning.signal_check import make_signal_check_tools
from tests.reasoning import test_signal_check as sc
from tests.reasoning.test_sta491_rerun_evaluability import seed_case_b

ROUTING = {"by_tree": {"stemi": ["note_a"]}, "by_qualifier": {"q_x": ["note_a"]}}
CLINICIAN = {"answers": [], "annotations": ""}


def _add_mapped_keys(state) -> None:
    with state.write("test_mapped") as tx:
        case = dict(tx.current(CASE_STORE))
        case["mapped_context_only"] = True
        case["clinician"] = dict(CLINICIAN)
        case["item_routing"] = dict(ROUTING)
        tx.replace(CASE_STORE, case)


def test_rerun_math_keeps_mapped_context_keys(tmp_path: Path, monkeypatch) -> None:
    state, graph, _config = seed_case_b(tmp_path, monkeypatch)
    _add_mapped_keys(state)
    window = sc._rerun_window(graph)
    window.subject = {}
    bind_rerun_window(state.run_dir, window)
    tools = make_signal_check_tools(state, {})
    move = next(t for t in tools if t.name == "move_fiducial")
    move.invoke({"lead": "V1", "beat": 0, "fiducial": "R_offsets", "sample": 470,
                 "reason": "R offset sits 30 samples too early; the J point is later."})
    result = rerun_math(state, load_overrides(state), window=window)
    assert result.reran is True
    case = state.read().payload(CASE_STORE)
    for key in MAPPED_CONTEXT_CASE_KEYS:
        assert key in case, key
    assert case["item_routing"] == ROUTING
    assert case["mapped_context_only"] is True
    assert case["clinician"] == CLINICIAN


def test_save_facts_merges_into_the_current_case(tmp_path: Path, monkeypatch) -> None:
    state, _graph, _config = seed_case_b(tmp_path, monkeypatch)
    stale = dict(state.read().payload(CASE_STORE))  # read before the routing is written
    assert "item_routing" not in stale
    _add_mapped_keys(state)
    save_facts(state, {"q_x": {"outcome": "applies"}}, case=stale)
    case = state.read().payload(CASE_STORE)
    assert case["item_routing"] == ROUTING
    assert case["qualifier_facts"] == {"q_x": {"outcome": "applies"}}
