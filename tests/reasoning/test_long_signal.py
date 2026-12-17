"""STA-173: long-signal tools rule_timeline, feature_series, inspect_beat_signal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tests.helpers.beat_rows import samples_from_rows
from symptom_detection.analysis_window import ANALYSIS_WINDOW_SECONDS
from symptom_detection.delineation_cache import clear_cache, get_cache
from symptom_detection.rule_cache import clear_rule_cache
from reasoning.long_signal import (
    SEGMENTS_PER_OUTPUT,
    BeatPoint,
    beat_to_beat_spread,
    feature_series_bins,
    format_feature_series,
    format_inspect_beat_signal,
    format_rule_timeline,
    in_band_run_merge_length,
    make_long_signal_tools,
    rule_timeline_for_branches,
    rule_timeline_from_series,
    _feature_name_candidates,
    _named_lead_mismatch,
)
from reasoning.rerun import SlotWindow, bind_rerun_window
from reasoning.run_overrides import KIND_FEATURE, KIND_RULE, append_entry
from reasoning.run_state import discard_reasoning_run_state
from reasoning.signal_check import make_signal_check_tools
from reasoning.tool_catalog import _REASONING_LEAD_GROUPS, lead_tool_names
from reasoning.workers import TREE_KIND, make_worker_tools, worker_own_message
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.delineation_runtime import DEFAULT_DELINEATOR as DEFAULT_DELINEATION_STRATEGY
from tests.reasoning.test_reasoning_workers import CONDUCTION_ID, _seed_linked
from tests.reasoning.test_signal_check import (
    FS,
    QRS_NODE,
    QRS_RULE,
    _leads,
    _rerun_window,
    _seed_window_run,
    _tool,
)


def _points(values: list[float], *, fs: int = FS, start_peak: int = 200) -> list[BeatPoint]:
    step = int(fs)
    return [
        BeatPoint(beat=index, value=float(value), r_peak=start_peak + index * step)
        for index, value in enumerate(values)
    ]


def test_noise_band_is_median_consecutive_abs_diff():
    spread = beat_to_beat_spread([10.0, 12.0, 11.0, 13.0])
    assert spread == 2.0


def test_run_merge_length_is_median_in_band_run_in_beats():
    values = [119.0, 121.0, 119.0, 80.0, 80.0, 150.0]
    length = in_band_run_merge_length(values, threshold=120.0, spread=2.0)
    assert length == 3


def test_steady_above_is_one_segment():
    payload = rule_timeline_from_series(_points([150.0] * 20), threshold=120.0, op=">=")
    assert payload["kind"] == "steady"
    assert payload["side"] == "above"
    assert payload["start"] == 0
    assert payload["end"] == 19
    assert payload["median"] == 150.0


def test_noise_around_threshold_is_borderline_not_oscillating():
    values = [119.0, 121.0, 118.0, 122.0, 120.0, 119.0, 121.0] * 3
    payload = rule_timeline_from_series(_points(values), threshold=120.0, op=">=")
    assert payload["kind"] == "borderline"
    assert "oscillat" not in json.dumps(payload).lower()
    assert payload["inspect_beat_signal"]["beat"] is not None
    assert payload["spread"] >= 1.0


def test_three_clear_episodes_are_listed():
    values = [80.0] * 20 + [150.0] * 20 + [80.0] * 20
    payload = rule_timeline_from_series(_points(values), threshold=120.0, op=">=")
    assert payload["kind"] == "segments"
    assert len(payload["segments"]) == 3
    assert [row["side"] for row in payload["segments"]] == ["below", "above", "below"]


def test_many_alternations_share_above_summary_and_full_lists_all():
    values = ([80.0] * 3 + [150.0] * 3) * 8
    points = _points(values)
    payload = rule_timeline_from_series(points, threshold=120.0, op=">=", fs=FS)
    assert payload["kind"] == "share_above"
    assert len(values) // 6 > SEGMENTS_PER_OUTPUT
    assert "share_above" in payload
    assert "median_above" in payload
    assert "median_below" in payload
    assert "longest_run_above" in payload
    assert payload["median_above"] == 150.0
    assert payload["median_below"] == 80.0
    assert payload["longest_run_above"] == 3
    assert payload["share_above"] == 0.5
    full = rule_timeline_from_series(points, threshold=120.0, op=">=", full=True, fs=FS)
    assert full["kind"] == "segments"
    assert len(full["segments"]) == 16


def test_feature_series_bins_cover_the_recording():
    points = _points([float(100 + index) for index in range(12)])
    payload = feature_series_bins(points, feature_id="qrs_duration", lead="V1")
    assert len(payload["bins"]) == SEGMENTS_PER_OUTPUT
    assert payload["bins"][0]["start"] == 0
    assert payload["bins"][-1]["end"] == 11
    covered = []
    for row in payload["bins"]:
        covered.extend(range(int(row["start"]), int(row["end"]) + 1))
    assert covered[0] == 0
    assert covered[-1] == 11
    assert "median" in payload["bins"][0]
    assert "min" in payload["bins"][0]
    assert "max" in payload["bins"][0]


def test_tool_catalog_groups_include_long_signal_names():
    grouped = {name for _gid, _title, names in _REASONING_LEAD_GROUPS for name in names}
    assert "rule_timeline" in grouped
    assert "feature_series" in grouped
    assert "inspect_beat_signal" in grouped
    lead = set(lead_tool_names("V8"))
    assert "rule_timeline" not in lead
    assert "move_fiducial" not in lead


def test_worker_and_signal_check_mount_long_signal_tools(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        worker_names = {getattr(item, "name", "") for item in make_worker_tools(state, {}, graph=window.graph)}
        kind_names = {
            getattr(item, "name", "")
            for item in TREE_KIND.make_tools(
                state,
                {},
                item=CONDUCTION_ID,
                worker=type("W", (), {"graph": window.graph, "llm": None, "model_name": "", "agent_name": "V5"})(),
            )
        }
        check_names = {getattr(item, "name", "") for item in make_signal_check_tools(state, {})}
        for name in ("rule_timeline", "feature_series", "inspect_beat_signal"):
            assert name in worker_names
            assert name in kind_names
            assert name in check_names
        docs = {item.name: item.description for item in make_long_signal_tools(state, graph=window.graph)}
        assert '{"rule_id": "Wide_QRS_Rule"}' in (docs["rule_timeline"] or "")
        assert '{"feature_id": "qrs_duration"' in (docs["feature_series"] or "")
        assert '{"lead": "V2", "beat": 4}' in (docs["inspect_beat_signal"] or "")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_unknown_id_lists_near_kb_ids_and_example(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        rule_err = format_rule_timeline(state, "wide_qrs_rul", graph=window.graph)
        assert rule_err.startswith("Error: rule_id:")
        assert "Allowed:" in rule_err
        assert QRS_RULE in rule_err
        assert "Example:" in rule_err
        assert '"rule_id"' in rule_err
        feat_err = format_feature_series(state, "qrs_widht", graph=window.graph)
        assert feat_err.startswith("Error: feature_id:")
        assert "Allowed:" in feat_err
        assert "qrs" in feat_err.lower() or QRS_NODE in feat_err
        assert "Example:" in feat_err
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_overrides_shown_in_all_three_outputs(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        append_entry(
            state,
            {
                "kind": KIND_RULE,
                "rule": QRS_RULE,
                "beats": "all",
                "value": False,
                "reason": "Paced beats; ST-T not readable.",
            },
        )
        append_entry(
            state,
            {
                "kind": KIND_FEATURE,
                "feature": QRS_NODE,
                "lead": "V1",
                "beats": "all",
                "new": 90.0,
                "reason": "Baseline artefact on this lead.",
            },
        )
        timeline = format_rule_timeline(state, QRS_RULE, graph=window.graph)
        series = format_feature_series(state, QRS_NODE, lead="V1", graph=window.graph)
        beat = format_inspect_beat_signal(state, "V1", 0, graph=window.graph)
        for raw in (timeline, series, beat):
            payload = json.loads(raw)
            assert payload.get("overrides")
            reasons = [str(item.get("reason") or "") for item in payload["overrides"]]
            assert any(reasons)
        assert "Paced beats; ST-T not readable." in timeline
        assert "Baseline artefact on this lead." in series
        assert any(
            str(item.get("reason") or "")
            for item in json.loads(beat).get("overrides") or []
        ) or "Baseline artefact on this lead." in beat
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_worker_own_message_starts_with_rule_timelines(tmp_path: Path):
    state, graph = _seed_linked(tmp_path)
    try:
        own = TREE_KIND.own_message(
            state,
            CONDUCTION_ID,
            worker=type("W", (), {"graph": graph, "prior_results": {}})(),
        )
        via_public = worker_own_message(state, CONDUCTION_ID, graph=graph)
        assert str(own.content) == str(via_public.content)
        text = str(own.content)
        assert "Your diagnosis is" in text
        assert not text.lstrip().startswith("Your diagnosis is")
        prefix = text.split("Your diagnosis is", 1)[0]
        assert "cond_rule" in prefix
        body = json.loads(prefix.strip().split("\n\n")[0])
        assert body.get("rule") == "cond_rule"
        assert body.get("kind") in {"steady", "borderline", "segments", "share_above", "empty"}
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_inspect_beat_signal_outside_old_window(tmp_path: Path):
    clear_cache()
    clear_rule_cache()
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    n_samples = int(ANALYSIS_WINDOW_SECONDS * FS) + 4000
    later_peak = int(ANALYSIS_WINDOW_SECONDS * FS) + 1200
    later_start = later_peak - 200
    later_end = later_peak + 200
    cache = get_cache(window.signal_id, DEFAULT_DELINEATION_STRATEGY, 0.0, n_samples)
    early = [
        HeartbeatRecord(
            beat_id=index,
            boundary=BeatBoundary(index * 400, index * 400 + 400),
            leads={"V1": {"R_peaks": 420 + index * 500, "R_onsets": 400 + index * 500, "R_offsets": 440 + index * 500}},
        )
        for index in range(3)
    ]
    later = HeartbeatRecord(
        beat_id=3,
        boundary=BeatBoundary(later_start, later_end),
        leads={"V1": {"R_peaks": later_peak, "R_onsets": later_peak - 20, "R_offsets": later_peak + 20}},
    )
    cache.add_beats([*early, later], 0, n_samples)
    cache.n_samples = n_samples
    from reasoning.run_state import CASE_STORE

    case = dict(state.read().payload(CASE_STORE))
    case["delineation_strategy"] = DEFAULT_DELINEATION_STRATEGY
    case["delineator_identity_digest"] = cache.identity_digest
    with state.write("record-delineation") as tx:
        tx.replace(CASE_STORE, case)
    measure_start, measure_end = later_start - 100, later_end + 100
    cleaned = {lead: np.zeros(measure_end - measure_start, dtype=float) for lead in _leads()}
    local_peak = later_peak - measure_start
    cleaned["V1"][local_peak] = 1.7
    extra = SlotWindow(
        slot_index=2,
        start=later_start,
        end=later_end,
        measure_start=measure_start,
        measure_end=measure_end,
        owned_beats=[
            HeartbeatRecord(
                beat_id=0,
                boundary=BeatBoundary(later_start - measure_start, later_end - measure_start),
                leads={"V1": {"R_peaks": local_peak, "R_onsets": local_peak - 20, "R_offsets": local_peak + 20}},
            )
        ],
        cleaned=cleaned,
        r_peaks_abs=[later_peak],
    )
    window.slots.append(extra)
    window.n_samples = n_samples
    bind_rerun_window(state.run_dir, window)
    try:
        tools = make_signal_check_tools(state, {})
        raw = _tool(tools, "inspect_beat_signal").invoke({"lead": "V1", "beat": 3})
        payload = json.loads(raw)
        assert payload["lead"] == "V1"
        assert len(payload["beats"]) == 1
        row = payload["beats"][0]
        assert row["beat"] == 3
        peak = row["delineation"]["r_peak"]
        samples = samples_from_rows(row["rows"])
        assert peak in samples
        assert samples[peak] == 1.7
        assert later_peak >= int(ANALYSIS_WINDOW_SECONDS * FS)
    finally:
        discard_reasoning_run_state(state.run_dir)
        clear_cache()
        clear_rule_cache()


def test_feature_series_tool_bins_cover_cached_values(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        raw = format_feature_series(state, QRS_NODE, lead="V1", graph=window.graph)
        payload = json.loads(raw)
        assert payload["bins"]
        assert payload["bins"][0]["start"] <= payload["bins"][-1]["end"]
        assert "median" in payload["bins"][0]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_named_lead_mismatch_is_a_tool_error():
    err = _named_lead_mismatch("ST_deviation_J_point_lead_V1", "V2")
    assert err is not None
    assert err.startswith("Error: lead:")
    assert "V1" in err
    assert "V2" in err
    assert _named_lead_mismatch("ST_deviation_J_point_lead_V1", "V1") is None
    assert _named_lead_mismatch("ST_deviation_J_point_lead_V1", None) is None


def test_feature_candidates_do_not_mix_leads():
    names = _feature_name_candidates("ST_deviation_J_point_lead_V1", None)
    assert "ST_deviation_J_point" not in names
    assert all("V2" not in item for item in names)


def test_rule_timeline_or_branches_summarise_the_firing_pair():
    n = 8
    below = _points([-0.95] * n)
    above = _points([1.6] * n)
    specs = [
        {
            "formula": "ST_deviation_J_point_lead_II >= 1 and ST_deviation_J_point_lead_III >= 1",
            "cutoffs": [
                ("ST_deviation_J_point_lead_II", ">=", 1.0),
                ("ST_deviation_J_point_lead_III", ">=", 1.0),
            ],
            "bare": "",
        },
        {
            "formula": "ST_deviation_J_point_lead_V1 >= 1 and ST_deviation_J_point_lead_V2 >= 1",
            "cutoffs": [
                ("ST_deviation_J_point_lead_V1", ">=", 1.0),
                ("ST_deviation_J_point_lead_V2", ">=", 1.0),
            ],
            "bare": "",
        },
    ]
    payload = rule_timeline_for_branches(
        specs,
        {
            "ST_deviation_J_point_lead_II": below,
            "ST_deviation_J_point_lead_III": below,
            "ST_deviation_J_point_lead_V1": above,
            "ST_deviation_J_point_lead_V2": above,
        },
        units_by_feature={
            "ST_deviation_J_point_lead_II": "mm",
            "ST_deviation_J_point_lead_V1": "mm",
        },
        rule_id="contiguous_st_elevation_pattern",
    )
    assert len(payload["branches"]) == 2
    assert payload["deciding_branch"] == "V1+V2"
    assert payload["side"] == "above"
    assert payload["kind"] == "steady"
    assert payload["unit"] == "mm"
    assert all(payload["fired_per_beat"][str(index)] == ["V1+V2"] for index in range(n))
    ii_row = next(row for row in payload["branches"] if row["id"] == "II+III")
    assert ii_row["side"] == "below"
    assert ii_row["fired_beats"] == []


def test_feature_series_rejects_lead_mismatch(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        raw = format_feature_series(
            state,
            "ST_deviation_J_point_lead_V3",
            lead="V2",
            graph=window.graph,
        )
        assert raw.startswith("Error: lead:")
        assert "V3" in raw
        assert "V2" in raw
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_feature_series_and_rule_timeline_fill_st_unit(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        series = json.loads(format_feature_series(state, "ST_deviation_J_point_lead_V3", graph=window.graph))
        timeline = json.loads(format_rule_timeline(state, "st_rule", graph=window.graph))
        assert series["unit"] == "mm"
        assert timeline["unit"] == "mm"
    finally:
        discard_reasoning_run_state(state.run_dir)
