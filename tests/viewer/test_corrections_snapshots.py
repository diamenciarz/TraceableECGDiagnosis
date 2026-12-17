"""STA-196 / WK6: math and corrected snapshots, switch, stale ids, modified flag."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from fastapi import HTTPException

from reasoning.diagnosis_ranking import rank_diagnoses
from reasoning.diagnosis_timeline import empty_diagnosis_timeline
from app.reasoning_cache import (
    ReasoningCacheEntry,
    clear_reasoning_cache,
    get_reasoning_cache,
    load_exact_entry,
    reasoning_cache_identity,
    run_key_from_graph_path,
    save_reasoning_cache,
)
from app.values_snapshots import (
    REASON_BEFORE_REASONING,
    REASON_MATH_CHANGED,
    apply_modified_flags,
    changed_rule_names,
    corrections_switch_state,
    math_run_id_for,
    refuse_reasoning_applied,
    selected_corrections_view,
    snapshot_present,
    update_math_run_id,
    write_math_values_snapshot,
)
from reasoning.overlay import infer_overlay, write_corrections_sidecar
from reasoning.preclose import STATUS_ABSENT, STATUS_PRESENT
from reasoning.rerun import rerun_math
from reasoning.run_overrides import KIND_FIDUCIAL, BY_SIGNAL_CHECK, append_entry, load_overrides
from reasoning.run_state import CASE_STORE, EVIDENCE_STORE, LEDGER_STORE, discard_reasoning_run_state
from tests.reasoning.test_signal_check import (
    AMP_RULE,
    QRS_RULE,
    ST_RULE,
    WIDE_QRS_ID,
    _evaluate,
    _rerun_window,
    _rule_values,
    _seed_window_run,
)

GRAPH_PATH = "run_x/Graph.graphml"


def _cache_dir(tmp_path: Path, monkeypatch):
    from app import reasoning_cache as reason_mod

    root = tmp_path / "reasoning_cache"
    monkeypatch.setattr(reason_mod, "CACHE_DIR", root)
    clear_reasoning_cache()
    return root


AGENT = "V10"


def _entry(window):
    """The exact-key entry for (V10, the default strategy): what the run and the viewer share."""
    agent, strategy = reasoning_cache_identity(AGENT, None)
    return load_exact_entry(window.signal_id, GRAPH_PATH, agent_version=agent, strategy=strategy)


def _read_cache(window):
    agent, strategy = reasoning_cache_identity(AGENT, None)
    return get_reasoning_cache(window.signal_id, GRAPH_PATH, 3.0, None, strategy, agent)


def _point_case_at_cache(state, window, graph_path: str = GRAPH_PATH) -> dict:
    case = dict(state.read().payload(CASE_STORE))
    case["signal_id"] = window.signal_id
    case["graph_path"] = graph_path
    case["graph"] = {"path": graph_path, "mtime_ns": 3_000_000_000}
    with state.write("case-ids") as tx:
        tx.replace(CASE_STORE, case)
    return case


def _rule_value_list(viz: list[dict], name: str):
    for rule in viz:
        if isinstance(rule, dict) and rule.get("rule_name") == name:
            return deepcopy(rule.get("value"))
    return None


def _write_math(window, state, tmp_path: Path) -> dict:
    case = _point_case_at_cache(state, window)
    viz = _evaluate(window)
    ranking = rank_diagnoses(viz)
    snap = write_math_values_snapshot(
        window.signal_id,
        GRAPH_PATH,
        visualization=viz,
        ranking=ranking,
        timeline=empty_diagnosis_timeline(window.n_samples),
        case=case,
        entry=_read_cache(window),
    )
    return snap


def _plant_present_ledger(state) -> None:
    rows = {
        WIDE_QRS_ID: {
            "status": STATUS_PRESENT,
            "decided_by": "agent",
            "evidence_ids": [],
            "beats": "all",
            "missing_fields": [],
            "note": "",
        },
        "ST_Elevation": {
            "status": STATUS_ABSENT,
            "decided_by": "agent",
            "evidence_ids": [],
            "beats": "all",
            "missing_fields": [],
            "note": "",
        },
    }
    with state.write("ledger") as tx:
        tx.replace(LEDGER_STORE, {"schema_version": 1, "rows": rows})
        tx.replace(EVIDENCE_STORE, {"schema_version": 1, "items": {}})


def _commit_sidecar(state, window) -> None:
    case = _point_case_at_cache(state, window)
    _plant_present_ledger(state)
    overlay = infer_overlay(case, state.read().payload(LEDGER_STORE), state.read().payload(EVIDENCE_STORE))
    sidecar = write_corrections_sidecar(state, overlay, case=case, report_markdown="", agent_name=AGENT)
    assert sidecar


def test_math_writes_snapshot_1_with_math_run_id(tmp_path: Path, monkeypatch):
    _cache_dir(tmp_path, monkeypatch)
    window = _rerun_window()
    state, viz = _seed_window_run(tmp_path / "math", window)
    try:
        snap = _write_math(window, state, tmp_path)
        assert snap["math_run_id"]
        assert snap["math_run_id"] == math_run_id_for(state.read().payload(CASE_STORE))
        names = {rule.get("rule_name") for rule in snap["visualization"]}
        assert QRS_RULE in names
        assert snap["ranking"]
        entry = _entry(window)
        assert entry is not None
        assert snapshot_present(entry.math_values)
        assert entry.math_values["math_run_id"] == snap["math_run_id"]
        assert not snapshot_present(entry.corrected_values)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_committed_fiducial_run_writes_snapshot_2_only_qrs_rule_differs(tmp_path: Path, monkeypatch):
    _cache_dir(tmp_path, monkeypatch)
    window = _rerun_window()
    state, viz = _seed_window_run(tmp_path / "fiducial", window)
    try:
        math_snap = _write_math(window, state, tmp_path)
        math_qrs = _rule_value_list(math_snap["visualization"], QRS_RULE)
        math_amp = _rule_value_list(math_snap["visualization"], AMP_RULE)
        math_st = _rule_value_list(math_snap["visualization"], ST_RULE)
        # Hand: R_onsets = peak-20, R_offsets = peak+20 → 40 samples at 500 Hz = 80 ms.
        # QRS_duration >= 120 is False on every beat before the edit.
        assert math_qrs == [False, False, False]
        append_entry(
            state,
            {
                "kind": KIND_FIDUCIAL,
                "lead": "V1",
                "beat": 0,
                "fiducial": "R_offsets",
                "old": 440,
                "new": 470,
                "reason": "R offset sits 30 samples too early; the J point is later.",
                "by": BY_SIGNAL_CHECK,
            },
        )
        result = rerun_math(state, load_overrides(state), window=window)
        assert result.reran is True
        # Hand: beat 0 offset 470 − onset 400 = 70 samples = 140 ms → True; beats 1–2 stay 80 ms.
        case_after = state.read().payload(CASE_STORE)
        assert _rule_values(case_after, QRS_RULE)[0] is True
        assert _rule_values(case_after, QRS_RULE)[1:] == [False, False]
        _commit_sidecar(state, window)
        entry = _entry(window)
        assert entry is not None
        corr = entry.corrected_values
        assert snapshot_present(corr)
        assert corr["math_run_id"] == math_snap["math_run_id"]
        corr_qrs = _rule_value_list(corr["visualization"], QRS_RULE)
        assert corr_qrs == [True, False, False]
        assert _rule_value_list(corr["visualization"], AMP_RULE) == math_amp
        assert _rule_value_list(corr["visualization"], ST_RULE) == math_st
        changed = changed_rule_names(math_snap, corr)
        assert changed == {QRS_RULE}

        clear_reasoning_cache()
        reloaded = _entry(window)
        assert reloaded is not None
        assert reloaded.math_values["math_run_id"] == math_snap["math_run_id"]
        assert reloaded.corrected_values["math_run_id"] == math_snap["math_run_id"]
        assert _rule_value_list(reloaded.corrected_values["visualization"], QRS_RULE) == [True, False, False]
        assert _rule_value_list(reloaded.math_values["visualization"], QRS_RULE) == [False, False, False]
    finally:
        clear_reasoning_cache()
        discard_reasoning_run_state(state.run_dir)


def test_switch_serves_one_snapshot_as_a_whole(tmp_path: Path, monkeypatch):
    _cache_dir(tmp_path, monkeypatch)
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "switch", window)
    try:
        math_snap = _write_math(window, state, tmp_path)
        append_entry(
            state,
            {
                "kind": KIND_FIDUCIAL,
                "lead": "V1",
                "beat": 0,
                "fiducial": "R_offsets",
                "old": 440,
                "new": 470,
                "reason": "J point is later.",
                "by": BY_SIGNAL_CHECK,
            },
        )
        rerun_math(state, load_overrides(state), window=window)
        _commit_sidecar(state, window)
        entry = _entry(window)
        assert entry is not None
        available, reason = corrections_switch_state(entry)
        assert available is True
        assert reason == ""
        corrected = selected_corrections_view(
            entry,
            applied="reasoning",
            math_visualization=list(math_snap["visualization"]),
            math_ranking=list(math_snap["ranking"]),
            math_timeline=dict(math_snap["timeline"]),
        )
        assert corrected["applied"] == "reasoning"
        assert _rule_value_list(corrected["visualization"], QRS_RULE) == [True, False, False]
        assert corrected["timeline"] == entry.corrected_values["timeline"]
        math_view = selected_corrections_view(
            entry,
            applied="math",
            math_visualization=list(math_snap["visualization"]),
            math_ranking=list(math_snap["ranking"]),
            math_timeline=dict(math_snap["timeline"]),
        )
        assert math_view["applied"] == "math"
        assert _rule_value_list(math_view["visualization"], QRS_RULE) == [False, False, False]
        assert math_view["timeline"] == entry.math_values["timeline"]
    finally:
        clear_reasoning_cache()
        discard_reasoning_run_state(state.run_dir)


def test_no_snapshot_2_refuses_reasoning_and_payload_explains(tmp_path: Path, monkeypatch):
    _cache_dir(tmp_path, monkeypatch)
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "before", window)
    try:
        _write_math(window, state, tmp_path)
        entry = _entry(window)
        assert entry is not None
        reason = refuse_reasoning_applied(entry)
        assert reason == REASON_BEFORE_REASONING
        available, payload_reason = corrections_switch_state(entry)
        assert available is False
        assert payload_reason == REASON_BEFORE_REASONING
        view = selected_corrections_view(
            entry,
            applied="reasoning",
            math_visualization=list(entry.math_values["visualization"]),
            math_ranking=list(entry.math_values["ranking"]),
            math_timeline=dict(entry.math_values["timeline"]),
        )
        assert view["applied"] == "math"
        assert view["reason"] == REASON_BEFORE_REASONING
        with pytest.raises(HTTPException) as exc:
            raise HTTPException(status_code=409, detail=refuse_reasoning_applied(entry) or "")
        assert REASON_BEFORE_REASONING in str(exc.value.detail)
    finally:
        clear_reasoning_cache()
        discard_reasoning_run_state(state.run_dir)


def test_stale_math_run_id_refuses_corrected_mode(tmp_path: Path, monkeypatch):
    _cache_dir(tmp_path, monkeypatch)
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "stale", window)
    try:
        _write_math(window, state, tmp_path)
        append_entry(
            state,
            {
                "kind": KIND_FIDUCIAL,
                "lead": "V1",
                "beat": 0,
                "fiducial": "R_offsets",
                "old": 440,
                "new": 470,
                "reason": "J point is later.",
                "by": BY_SIGNAL_CHECK,
            },
        )
        rerun_math(state, load_overrides(state), window=window)
        _commit_sidecar(state, window)
        entry = _entry(window)
        assert entry is not None
        assert corrections_switch_state(entry)[0] is True

        case = dict(state.read().payload(CASE_STORE))
        reads = dict(case.get("reads") or {})
        rules = dict(reads.get("rules") or {})
        st_row = dict(rules.get(ST_RULE) or {})
        st_row["satisfied"] = not bool(st_row.get("satisfied"))
        outputs = dict(st_row.get("outputs") or {"0": False, "1": False, "2": False})
        st_row["outputs"] = {key: (not bool(value) if key == "0" else value) for key, value in outputs.items()}
        rules[ST_RULE] = st_row
        reads["rules"] = rules
        case["reads"] = reads
        with state.write("stale-math") as tx:
            tx.replace(CASE_STORE, case)
        new_id = update_math_run_id(window.signal_id, GRAPH_PATH, case)
        entry = _entry(window)
        assert entry is not None
        assert new_id != entry.corrected_values["math_run_id"]
        available, reason = corrections_switch_state(entry)
        assert available is False
        assert "Math changed after reasoning" in reason
        assert refuse_reasoning_applied(entry) == REASON_MATH_CHANGED
        view = selected_corrections_view(
            entry,
            applied="reasoning",
            math_visualization=list(entry.math_values["visualization"]),
            math_ranking=list(entry.math_values["ranking"]),
            math_timeline=dict(entry.math_values["timeline"]),
        )
        assert view["applied"] == "math"
        assert "Math changed after reasoning" in view["reason"]
        assert view["timeline"] == entry.math_values["timeline"]

        same = update_math_run_id(window.signal_id, GRAPH_PATH, case)
        assert same == new_id
        # Restore the original math id: a rerun that does not change math keeps the switch.
        entry.math_values["math_run_id"] = entry.corrected_values["math_run_id"]
        save_reasoning_cache(window.signal_id, run_key_from_graph_path(GRAPH_PATH), entry)
        assert corrections_switch_state(entry)[0] is True
    finally:
        clear_reasoning_cache()
        discard_reasoning_run_state(state.run_dir)


def test_modified_true_only_for_cards_whose_values_differ(tmp_path: Path, monkeypatch):
    _cache_dir(tmp_path, monkeypatch)
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "modified", window)
    try:
        math_snap = _write_math(window, state, tmp_path)
        append_entry(
            state,
            {
                "kind": KIND_FIDUCIAL,
                "lead": "V1",
                "beat": 0,
                "fiducial": "R_offsets",
                "old": 440,
                "new": 470,
                "reason": "J point is later.",
                "by": BY_SIGNAL_CHECK,
            },
        )
        rerun_math(state, load_overrides(state), window=window)
        _commit_sidecar(state, window)
        entry = _entry(window)
        assert entry is not None
        viz, ranking = apply_modified_flags(
            entry.math_values,
            entry.corrected_values,
            visualization=list(entry.corrected_values["visualization"]),
            ranking=list(entry.corrected_values["ranking"]),
        )
        by_rule = {rule.get("rule_name"): rule for rule in viz}
        assert by_rule[QRS_RULE]["modified"] is True
        assert by_rule[AMP_RULE]["modified"] is False
        assert by_rule[ST_RULE]["modified"] is False
        wide = next(item for item in ranking if item.get("name") == WIDE_QRS_ID)
        assert wide["modified"] is True
        st_dx = next((item for item in ranking if item.get("name") == "ST_Elevation"), None)
        if st_dx is not None:
            assert st_dx["modified"] is False

        noop = ReasoningCacheEntry(
            math_values=math_snap,
            corrected_values=deepcopy(math_snap),
        )
        viz2, ranking2 = apply_modified_flags(
            noop.math_values,
            noop.corrected_values,
            visualization=list(noop.corrected_values["visualization"]),
            ranking=list(noop.corrected_values["ranking"]),
        )
        assert all(rule.get("modified") is False for rule in viz2)
        assert all(item.get("modified") is False for item in ranking2)
    finally:
        clear_reasoning_cache()
        discard_reasoning_run_state(state.run_dir)
