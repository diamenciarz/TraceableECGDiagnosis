"""Regression tests for feature_series lead validation and Allowed lists."""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.long_signal import (
    _allowed_leads_for_feature,
    _feature_series_example,
    _known_feature_ids,
    _resolvable_feature_ids,
    format_feature_series,
)
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from tests.reasoning.test_signal_check import QRS_NODE, _rerun_window, _seed_window_run


def _allowed_from_error(text: str) -> list[str]:
    marker = "Allowed: "
    start = text.find(marker)
    assert start >= 0, text
    rest = text[start + len(marker) :]
    if ". Example:" in rest:
        rest = rest.split(". Example:", 1)[0]
    elif rest.endswith("."):
        rest = rest[:-1]
    return [item.strip() for item in rest.split(",") if item.strip() and item.strip() != "(none)"]


def _case_with_global_qrs(state: ReasoningRunState) -> None:
    with state.write("test") as tx:
        case = dict(state.read().payload(CASE_STORE))
        reads = dict(case.get("reads") or {})
        features = dict(reads.get("features") or {})
        features["qrs_duration"] = {
            "id": "qrs_duration",
            "stem": "qrs_duration",
            "values": {"0": 90.0, "1": 91.0, "2": 92.0},
            "unit": "ms",
        }
        reads["features"] = features
        case["reads"] = reads
        tx.replace(CASE_STORE, case)


def test_global_qrs_duration_accepts_leads_listed_in_old_error(tmp_path: Path) -> None:
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "global", window)
    try:
        _case_with_global_qrs(state)
        assert _allowed_leads_for_feature("qrs_duration", state.read().payload(CASE_STORE), None) is None
        for lead in ("II", "ii", "V1", "v1"):
            raw = format_feature_series(state, "qrs_duration", lead=lead, graph=window.graph)
            assert not raw.startswith("Error:"), raw
            payload = json.loads(raw)
            assert payload.get("n", 0) >= 1
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_per_lead_feature_accepts_normalized_lead(tmp_path: Path) -> None:
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "per_lead", window)
    try:
        allowed = _allowed_leads_for_feature(QRS_NODE, state.read().payload(CASE_STORE), None)
        assert allowed == ["V1"]
        for lead in ("V1", "v1"):
            raw = format_feature_series(state, QRS_NODE, lead=lead, graph=window.graph)
            assert not raw.startswith("Error:"), raw
            payload = json.loads(raw)
            assert payload.get("n", 0) >= 1
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_lead_error_lists_exact_accepted_set_not_all_standard_leads(tmp_path: Path) -> None:
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "reject", window)
    try:
        raw = format_feature_series(
            state,
            "ST_deviation_J_point_lead_V3",
            lead="V2",
            graph=window.graph,
        )
        assert raw.startswith("Error: lead:")
        allowed = _allowed_from_error(raw)
        assert allowed == ["V3"]
        assert "II" not in allowed
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_allowed_lead_from_error_is_accepted_for_seeded_qrs(tmp_path: Path) -> None:
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "roundtrip", window)
    try:
        spec = _allowed_leads_for_feature(QRS_NODE, state.read().payload(CASE_STORE), None)
        assert spec == ["V1"]
        for lead in spec:
            raw = format_feature_series(state, QRS_NODE, lead=lead, graph=window.graph)
            assert not raw.startswith("Error:"), raw
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_offered_feature_ids_are_the_resolvable_ids(tmp_path: Path) -> None:
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "one_source", window)
    try:
        case = state.read().payload(CASE_STORE)
        offered = _resolvable_feature_ids(case, window.graph, state)
        known = _known_feature_ids(case, window.graph, state)
        assert offered
        assert set(item.lower() for item in offered) <= set(item.lower() for item in known)
        for ident in offered:
            raw = format_feature_series(state, ident, graph=window.graph)
            assert "is not a feature_id" not in raw, raw
            assert "has no values on this recording" not in raw, raw
            payload = json.loads(raw)
            assert payload.get("n", 0) >= 1
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_qrs_duration_graph_casing_resolves_to_stored_values(tmp_path: Path) -> None:
    window = _rerun_window()
    window.graph.add_node("QRS_duration", type="ECG", unit="ms")
    state, _viz = _seed_window_run(tmp_path / "qrs_case", window)
    try:
        _case_with_global_qrs(state)
        raw = format_feature_series(state, "QRS_duration", graph=window.graph)
        assert not raw.startswith("Error:"), raw
        payload = json.loads(raw)
        assert payload.get("n", 0) >= 1
        miss = format_feature_series(state, "qrs_widht", graph=window.graph)
        assert "Example:" in miss
        example = json.loads(miss.split("Example:", 1)[1].strip().rstrip("."))
        retry = format_feature_series(
            state, example["feature_id"], lead=example.get("lead"), graph=window.graph
        )
        assert not retry.startswith("Error:"), retry
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_feature_series_example_omits_lead_unless_feature_is_per_lead() -> None:
    assert _feature_series_example("qrs_duration", None) == {"feature_id": "qrs_duration"}
    assert _feature_series_example("qrs_duration", []) == {"feature_id": "qrs_duration"}
    assert _feature_series_example("qrs_duration", ["V1"]) == {
        "feature_id": "qrs_duration",
        "lead": "V1",
    }
