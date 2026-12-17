"""STA-491 (follow-up to STA-487, which stays closed): a signal-check rerun recomputes rule
evaluability from the patient values the run kept, and does not reopen code-preclosed rows.

Case B shape: the real case B KB (kb160701), run seeded with exact values age=61, SBP=138,
chest_pain=true, then a fiducial edit and the math rerun the signal check performs.
"""

from __future__ import annotations

from pathlib import Path

from reasoning.seed import _load_graph

from reasoning.preclose import apply_preclose
from reasoning.rerun import bind_rerun_window, rerun_math
from reasoning.run_overrides import load_overrides
from reasoning.run_state import CASE_STORE, LEDGER_STORE, discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run
from reasoning.signal_check import make_signal_check_tools
from reasoning.turn_loop import load_package_config
from tests.reasoning import test_signal_check as sc

KB = Path(__file__).resolve().parents[1] / "fixtures" / "caseB" / "real" / "kb160701_Graph.graphml"
CASE_B_VALUES = {"age": 61, "chest_pain": True, "systolic_blood_pressure": 138}
RULES = ("st_elevation_mi_pattern", "simple_risk_index", "rule_low_simple_risk_mortality")
PRECLOSED = {
    "low_simple_risk_mortality": ("present", "code"),
    "high_simple_risk_mortality": ("absent", "code"),
    "intermediate_simple_risk_mortality": ("absent", "code"),
}


def _rules(state) -> dict:
    return state.read().payload(CASE_STORE)["evaluability"]["rules"]


def _statuses(state) -> dict:
    rows = state.read().payload(LEDGER_STORE)["rows"]
    return {name: (rows[name]["status"], rows[name]["decided_by"]) for name in PRECLOSED if name in rows}


def _add_lead_ii(monkeypatch) -> None:
    """heart_rate reads lead II; the shared fixture beats only carry V1 and V3."""
    original = sc._beat

    def beat(beat_id: int, start: int, peak: int):
        made = original(beat_id, start, peak)
        made.leads["II"] = dict(made.leads["V1"])
        return made

    monkeypatch.setattr(sc, "_beat", beat)


def seed_case_b(tmp_path: Path, monkeypatch):
    """A run seeded like case B: the real KB, exact values age=61, SBP=138, chest_pain=true."""
    _add_lead_ii(monkeypatch)
    graph = _load_graph(KB)
    config = load_package_config()
    seed_window = sc._rerun_window(graph)
    seed_window.subject = dict(CASE_B_VALUES)
    viz = sc._evaluate(seed_window)
    beats = sc._window_beats_from_slots(seed_window.slots, seed_window.fs, [])
    state = seed_reasoning_run(
        tmp_path / "run",
        graph=graph,
        visualization=viz,
        beats=beats,
        signal_id=seed_window.signal_id,
        fs=seed_window.fs,
        slot_range="all",
        window_start_s=seed_window.window_start_s,
        window_end_s=seed_window.window_end_s,
        config=config,
        persist=True,
        labels={"patient_values": dict(CASE_B_VALUES)},
        patient_values=dict(CASE_B_VALUES),
        patient_values_mode="exact",
    )
    return state, graph, config


def test_sta491_rerun_keeps_rule_evaluability_and_preclosed_rows(tmp_path: Path, monkeypatch):
    state, graph, config = seed_case_b(tmp_path, monkeypatch)
    # The rerun window is rebuilt from disk: it carries no patient values.
    rerun_window = sc._rerun_window(graph)
    rerun_window.subject = {}
    bind_rerun_window(state.run_dir, rerun_window)
    try:
        early_rules = _rules(state)
        for name in RULES:
            assert early_rules[name]["missing_patient"] is False, name
        assert _statuses(state) == PRECLOSED
        tools = make_signal_check_tools(state, {})
        move = next(t for t in tools if t.name == "move_fiducial")
        move.invoke({"lead": "V1", "beat": 0, "fiducial": "R_offsets", "sample": 470,
                     "reason": "R offset sits 30 samples too early; the J point is later."})
        result = rerun_math(state, load_overrides(state), window=rerun_window)
        assert result.reran is True
        apply_preclose(state, graph=result.graph, visualization=result.visualization, config=config, case=result.case)
        late_rules = _rules(state)
        for name in RULES:
            assert not late_rules[name].get("missing_patient"), name
        assert late_rules["simple_risk_index"]["status"] == "fired"
        assert _statuses(state) == PRECLOSED
    finally:
        discard_reasoning_run_state(state.run_dir)
