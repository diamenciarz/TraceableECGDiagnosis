"""STA-480: beat values are keyed by beat id, never by list index or sample position.

Real case B fixtures only:
- ``tests/fixtures/caseB/real/caseB_rules_stage.json`` (45 engine visualization rows, 11 beats)
- ``tests/fixtures/caseB/real/caseB_delineation_stage.json`` (QTc live path)
- ``tests/fixtures/caseB_rerun/state/case.v000167.json`` (the real frozen case reads)

One test group per acceptance criterion (AC1-AC11, AC13); AC12 is the viewer vitest.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.values_snapshots import (
    math_run_id_for_results,
    stub_case_from_visualization,
    write_math_values_snapshot,
)
from evaluation.staff_eval import PositiveSpec, detections_from_rules
from reasoning import diagnosis_ranking as dr
from reasoning.case_builder import _math_rules_from_case, _rule_value_pairs
from reasoning.diagnosis_ranking import apply_math_ranking, collect_boolean_truthy_beats, rule_truthy_beats
from reasoning.diagnosis_timeline import _peak_for_ordinal, _resolve_peak
from reasoning.report_model import UNATTRIBUTED_KEY, feature_snapshot
from symptom_detection import AnomalyDetector as ad_module
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord, build_ir_from_heartbeat_records
from symptom_detection.signal_eval import _build_per_hit_regions

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
REAL = FIXTURES / "caseB" / "real"
V167 = FIXTURES / "caseB_rerun" / "state" / "case.v000167.json"


def _stage() -> dict[str, Any]:
    return json.loads((REAL / "caseB_rules_stage.json").read_text(encoding="utf-8"))


def _viz() -> list[dict[str, Any]]:
    return copy.deepcopy(_stage()["visualization"])


def _rule(name: str) -> dict[str, Any]:
    return next(r for r in _viz() if r["rule_name"] == name)


def _peaks() -> list[int]:
    return [int(b["r_peak_sample"]) for b in _stage()["beats"]]


def _v167() -> dict[str, Any]:
    return json.loads(V167.read_text(encoding="utf-8"))


def _walk(trace: dict[str, Any]):
    yield trace
    for child in trace.get("components") or []:
        yield from _walk(child)


def _traces(viz: list[dict[str, Any]]):
    for rule in viz:
        for top in rule.get("triggered_symptoms") or []:
            yield from _walk(top)


# ---------------------------------------------------------------- AC1 / AC2


def test_ac1_stub_keys_are_beat_ids_not_list_index():
    stub = stub_case_from_visualization(_viz())
    assert sorted(stub["reads"]["rules"]["rule_six_lead_st_depression"]["outputs"]) == ["10", "5", "6", "8", "9"]
    assert sorted(stub["reads"]["features"]["ST_deviation_J_point_lead_I"]["values"], key=int) == [
        str(i) for i in range(2, 11)
    ]


def test_ac1_stub_keys_equal_the_real_v167_keys():
    case = _v167()
    stub = stub_case_from_visualization(_viz())
    # rules the stage evaluated to a non-empty list; the stage row of e.g. large_st_deviation_score
    # is an empty list while v167 holds later outputs, so there is nothing to compare there
    staged = {r["rule_name"] for r in _stage()["visualization"] if r.get("value")}
    rules_checked = 0
    for name, real in case["reads"]["rules"].items():
        if name not in staged or not real.get("outputs"):
            continue
        assert set(stub["reads"]["rules"][name]["outputs"]) == set(real["outputs"]), name
        rules_checked += 1
    assert rules_checked >= 5
    features_checked = 0
    for name, real in case["reads"]["features"].items():
        values = real.get("values") or {}
        if name not in stub["reads"]["features"] or set(values) == {"0"}:
            continue  # scalar features are beat 0 by convention (pack.trace_pairs)
        if real.get("lead") is None:
            continue  # derived joins: the stage trace of st_deviation_score_12_lead carries ids 0..4, v167 5..10
        assert set(stub["reads"]["features"][name]["values"]) == set(values), name
        features_checked += 1
    assert features_checked >= 10


def test_ac2_missing_ids_are_unattributed_not_zero_to_n():
    rule = _rule("rule_six_lead_st_depression")
    rule.pop("beat_ids")
    for trace in _traces([rule]):
        trace.pop("beat_ids", None)
    stub = stub_case_from_visualization([rule])
    row = stub["reads"]["rules"]["rule_six_lead_st_depression"]
    assert row["outputs"] == {}
    assert row["unattributed_outputs"] == [True, False, True, True, False]
    # feature values with no ids do not become fake beats either
    for node, feature in stub["reads"]["features"].items():
        assert not feature["values"], node
    # the id-less feature values stay visible as an unattributed list (as _freeze_features does)
    lead_i = stub["reads"]["features"]["ST_deviation_J_point_lead_I"]
    assert len(lead_i["unattributed_values"]) == 9


def test_ac2_scalar_feature_stays_beat_zero():
    viz = [
        {
            "rule_name": "r",
            "value": True,
            "satisfied": True,
            "triggered_symptoms": [{"node_name": "heart_rate", "value": 74.5}],
        }
    ]
    stub = stub_case_from_visualization(viz)
    assert stub["reads"]["features"]["heart_rate"]["values"] == {"0": 74.5}


# ---------------------------------------------------------------- AC3


def test_ac3_truthy_beats_with_ids():
    rule = _rule("rule_six_lead_st_depression")
    assert rule_truthy_beats(rule) == {5, 8, 9}
    assert collect_boolean_truthy_beats(rule) == {5, 8, 9}


def _six_lead_without_ids() -> dict[str, Any]:
    rule = _rule("rule_six_lead_st_depression")
    rule.pop("beat_ids")
    rule["indexes"] = {"kind": "points", "points": [2115, 2834], "ranges": []}
    for trace in _traces([rule]):
        trace.pop("beat_ids", None)
        trace["indexes"] = {"kind": "points", "points": [2115, 2834], "ranges": []}
    return rule


def test_ac3_without_ids_no_beats_and_leftovers_deleted():
    rule = _six_lead_without_ids()
    assert rule_truthy_beats(rule) == set()
    assert collect_boolean_truthy_beats(rule) == set()
    assert not hasattr(dr, "collect_truthy_beats")
    assert not hasattr(dr, "_indexes_points")


# ---------------------------------------------------------------- AC5


def test_ac5_ranking_positive_pin_with_ids():
    ranking = apply_math_ranking(_viz(), _peaks())
    row = next(r for r in ranking if r["name"] == "multivessel_or_left_main_ischemia")
    assert row["active_r_peaks"] == [3902, 6475, 7523]


def test_ac5_points_are_not_beat_keys():
    viz = [_six_lead_without_ids()]
    ranking = apply_math_ranking(viz, _peaks())
    row = next(r for r in ranking if r["name"] == "multivessel_or_left_main_ischemia")
    assert row["active_r_peaks"] == []


def test_ac5_sample_that_is_a_peak_is_not_an_ordinal():
    """Ids that equal R-peak samples (2115) are out-of-range ordinals, not beats."""
    rule = _rule("rule_six_lead_st_depression")
    rule["beat_ids"] = [2115, 2834, 3902, 6475, 7523]
    ranking = apply_math_ranking([rule], _peaks())
    row = next(r for r in ranking if r["name"] == "multivessel_or_left_main_ischemia")
    assert row["active_r_peaks"] == []


# ---------------------------------------------------------------- AC4 (per-hit regions)


def _lists_with_positions():
    for trace in _traces(_viz()):
        value = trace.get("value")
        idx = trace.get("indexes") or {}
        pos = idx.get("points") or idx.get("ranges")
        if isinstance(value, list) and value and pos and trace.get("beat_ids") and trace.get("lead"):
            yield trace, pos


def _is_stage_qtc(trace: dict[str, Any]) -> bool:
    return "qtc" in str(trace.get("node_name") or "").lower()


def test_ac4_pins_on_real_traces():
    viz = _viz()
    traces = {t["node_name"]: t for t in _traces(viz) if t.get("lead")}
    # aVF idx 1 -> point 1241 (beat 2)
    avf = traces["ST_deviation_J_point_lead_aVF"]
    avf = dict(avf, value=[False, True] + [False] * (len(avf["value"]) - 2))
    hits = _build_per_hit_regions(avf)
    assert [(h["point"], h["value_index"]) for h in hits] == [(1241, 1)]
    assert avf["beat_ids"][1] == 2
    # V5 truthy idxs 0,1,2,5,6 -> beats 2,3,4,7,8
    v5 = dict(traces["ST_deviation_J_point_lead_V5"])
    v5["value"] = [i in {0, 1, 2, 5, 6} for i in range(len(v5["value"]))]
    hits = _build_per_hit_regions(v5)
    assert [h["value_index"] for h in hits] == [0, 1, 2, 5, 6]
    assert [v5["beat_ids"][h["value_index"]] for h in hits] == [2, 3, 4, 7, 8]
    # av_nodal_pr_prolongation idx 1 -> range [7138, 7471] (beat 9)
    pr = traces["av_nodal_pr_prolongation"]
    hits = _build_per_hit_regions(pr)
    assert [(h["range"], h["point"]) for h in hits] == [([7138, 7471], None)]
    assert pr["beat_ids"][hits[0]["value_index"]] == 9


def test_ac4_every_hit_lies_in_its_beat_window_and_lengths_match():
    peaks = _peaks()
    checked = 0
    for trace, pos in _lists_with_positions():
        if _is_stage_qtc(trace):
            continue  # frozen pre-fix stage artifact; the live QTc test covers it
        assert len(pos) == len(trace["value"]), trace["node_name"]  # :364-383 is dead on case B
        all_true = dict(trace, value=[True] * len(trace["value"]))
        hits = _build_per_hit_regions(all_true)
        assert len(hits) == len(trace["value"])
        for hit in hits:
            beat = trace["beat_ids"][hit["value_index"]]
            lo = peaks[beat - 1] if beat > 0 else 0
            hi = peaks[beat + 1] if beat + 1 < len(peaks) else float("inf")
            sample = hit["point"] if hit["point"] is not None else hit["range"][0]
            end = hit["point"] if hit["point"] is not None else hit["range"][1]
            assert lo < sample and end < hi, (trace["node_name"], beat, hit)
            checked += 1
    assert checked > 300


def test_ac4_fallback_branch_is_unreachable_on_case_b():
    for trace, pos in _lists_with_positions():
        if _is_stage_qtc(trace):
            continue
        hits = _build_per_hit_regions(dict(trace, value=[True] * len(trace["value"])))
        assert all(hit["value_index"] is not None for hit in hits)


def _qtc_traces() -> dict[str, dict[str, Any]]:
    stage = json.loads((REAL / "caseB_delineation_stage.json").read_text(encoding="utf-8"))["output"]
    beats = [
        HeartbeatRecord(
            beat_id=int(b["beat_id"]),
            boundary=BeatBoundary(int(b["start"]), int(b["end"])),
            leads=b["leads"],
            anchor=b.get("anchor"),
        )
        for b in stage["beats"]
    ]
    ir = build_ir_from_heartbeat_records(beats, fs=int(stage["fs"]), lead_names=stage["lead_order"], signal_length=9000)
    detector = AnomalyDetector.from_graphml(REAL / "kb160701_Graph.graphml")
    signals = {lead: np.zeros(9000) for lead in stage["lead_order"]}
    out: dict[str, dict[str, Any]] = {}
    for name in ("QTc_Bazett", "qtc_bazett_over_500"):
        out[name] = detector._evaluate_symptom(name, signals, int(stage["fs"]), ir, _cache={}).trace
    return out


QT_RANGES = {4: [2791, 3310], 5: [3742, 4222], 8: [6435, 6965]}


def test_ac4_live_qtc_highlights_are_the_qt_ranges_of_the_flagged_beats():
    traces = _qtc_traces()
    for name, trace in traces.items():
        assert trace["beat_ids"] == [3, 4, 5, 8, 9], name
        assert trace["indexes"]["kind"] == "ranges", (name, trace["indexes"])
        assert trace["indexes"]["points"] == []
        assert len(trace["indexes"]["ranges"]) == len(trace["value"]) == len(trace["beat_ids"])
    flagged = traces["qtc_bazett_over_500"]
    assert [bool(v) for v in flagged["value"]] == [False, True, True, True, False]
    hits = _build_per_hit_regions(flagged)
    assert [h["range"] for h in hits] == [QT_RANGES[4], QT_RANGES[5], QT_RANGES[8]]
    assert all(h["point"] is None for h in hits)
    beats = {b["beat_id"]: b for b in json.loads((REAL / "caseB_delineation_stage.json").read_text())["output"]["beats"]}
    peaks = _peaks()
    for hit, beat in zip(hits, (4, 5, 8)):
        lead_ii = beats[beat]["leads"]["II"]
        assert hit["range"] == [lead_ii["R_onsets"], lead_ii["T_offsets"]]
        lo, hi = peaks[beat - 1], peaks[beat + 1]
        assert lo < hit["range"][0] and hit["range"][1] < hi


def test_ac4_live_fridericia_returns_ranges_too():
    from symptom_detection.ecg_features import metric_QTc_Fridericia

    stage = json.loads((REAL / "caseB_delineation_stage.json").read_text(encoding="utf-8"))["output"]
    beats = [
        HeartbeatRecord(int(b["beat_id"]), BeatBoundary(int(b["start"]), int(b["end"])), b["leads"])
        for b in stage["beats"]
    ]
    _values, ranges, _lf, ids = metric_QTc_Fridericia({"sampling_rate": 1000}, beats, "II")
    ranges = np.asarray(ranges)
    assert ranges.shape == (len(ids), 2) and len(ids) == len(_values)
    assert ranges[list(ids).index(4)].tolist() == QT_RANGES[4]


# ---------------------------------------------------------------- AC6


def test_ac6_mini_from_rule_does_not_index_by_list_position():
    rule = _rule("rule_six_lead_st_depression")
    assert ad_module._mini_from_rule(rule, 5)["satisfied"] is True  # id 5 is slot 0, true
    assert ad_module._mini_from_rule(rule, 8)["satisfied"] is True
    # ids dropped: slot 2 is True, but without ids there is no value for beat 2
    bare = dict(rule)
    bare.pop("beat_ids")
    assert ad_module._mini_from_rule(bare, 2) == {"unavailable": False, "satisfied": False, "value": None}
    # wrong-length ids
    short = dict(rule, beat_ids=[5, 6])
    assert ad_module._mini_from_rule(short, 2) == {"unavailable": False, "satisfied": False, "value": None}


def test_ac6_mini_from_diagnosis_does_not_index_by_list_position():
    snap = {"value": [True, False, True, True, False], "beat_ids": [5, 6, 8, 9, 10], "available": True}
    assert ad_module._mini_from_diagnosis(snap, 8)["satisfied"] is True
    bare = {"value": snap["value"], "available": True}
    assert ad_module._mini_from_diagnosis(bare, 2) == ad_module._unavailable_probe_row()
    short = dict(snap, beat_ids=[5, 6])
    assert ad_module._mini_from_diagnosis(short, 2) == ad_module._unavailable_probe_row()


# ---------------------------------------------------------------- AC7


def test_ac7_a_sample_is_not_a_beat_key():
    peaks = _peaks()
    assert _peak_for_ordinal(3, peaks) == 2115
    assert _peak_for_ordinal(2115, peaks) is None
    assert _resolve_peak(3, peaks) == 2115
    assert _resolve_peak(2115, peaks) is None


# ---------------------------------------------------------------- AC8


def test_ac8_feature_snapshot_does_not_key_a_sample():
    beats = _stage()["beats"]
    trace = {"node_name": "ST_deviation_J_point_lead_I", "value": [1.0, 2.0], "beat_ids": [3, 2115]}
    snap = feature_snapshot([{"rule_name": "r", "triggered_symptoms": [trace]}], beats)
    assert snap["ST_deviation_J_point_lead_I"] == {"2115": 1.0}  # ordinal 3 -> R peak 2115; sample 2115 dropped
    # real viz: only R-peak samples of the 11 beats appear as keys
    real = feature_snapshot(_viz(), beats)
    keys = {k for row in real.values() for k in row if k not in {"recording", UNATTRIBUTED_KEY}}
    assert keys <= {str(p) for p in _peaks()}


# ---------------------------------------------------------------- AC9


def test_ac9_no_outputs_rule_has_no_fabricated_beat_zero():
    case = _v167()
    row = case["reads"]["rules"]["rule_six_lead_st_depression"]
    row["outputs"] = {}
    row["recording_output"] = None
    row["ecg_dependent"] = True
    rules = _math_rules_from_case(case, "multivessel_or_left_main_ischemia", {"rules": ["rule_six_lead_st_depression"]})
    assert rules and rules[0]["beat_ids"] != [0]
    assert rules[0]["beat_ids"] == []


# ---------------------------------------------------------------- AC10


def test_ac10_stub_active_ordinals_are_ordinals_matching_v167():
    viz = _viz()
    peaks = _peaks()
    ranking = apply_math_ranking(viz, peaks)
    stub = stub_case_from_visualization(viz, ranking, peaks=peaks)
    real = {c["id"]: c["active_ordinals"] for c in _v167()["candidates"]}
    row = next(c for c in stub["candidates"] if c["id"] == "multivessel_or_left_main_ischemia")
    assert row["active_ordinals"] == real["multivessel_or_left_main_ischemia"] == [5, 8, 9]


def test_ac10_peaks_flow_through_math_run_id_and_snapshot_writer():
    viz = _viz()
    peaks = _peaks()
    ranking = apply_math_ranking(viz, peaks)
    with_peaks = math_run_id_for_results(None, viz, ranking, peaks=peaks)
    shifted = math_run_id_for_results(None, viz, ranking, peaks=[p + 1 for p in peaks])
    assert with_peaks == math_run_id_for_results(None, viz, ranking, peaks=peaks)
    # the stub hashes ordinals, so shifting the sample positions of the same beats changes nothing
    # (ranking is held fixed here: ordinal = index of the active peak in the list)
    assert shifted != with_peaks  # the active peaks no longer appear in the shifted list
    import inspect

    assert "peaks" in inspect.signature(write_math_values_snapshot).parameters


def test_ac10_signal_service_passes_window_peaks():
    src = (Path(__file__).resolve().parents[2] / "src" / "app" / "signal_service.py").read_text(encoding="utf-8")
    call = src[src.index("write_math_values_snapshot(\n"):]
    call = call[: call.index(")\n")]
    assert "peaks=window_peaks" in call


# ---------------------------------------------------------------- AC11


def test_ac11_rule_value_pairs_use_the_accessor():
    rule = _rule("rule_six_lead_st_depression")
    assert _rule_value_pairs(rule) == list(zip([5, 6, 8, 9, 10], rule["value"]))
    # a bool id is not a beat id: the accessor leaves the list unattributed
    assert _rule_value_pairs(dict(rule, beat_ids=[True, 6, 8, 9, 10])) is None
    assert _rule_value_pairs(dict(rule, beat_ids=[5, 6])) is None
    bare = dict(rule)
    bare.pop("beat_ids")
    assert _rule_value_pairs(bare) is None


# ---------------------------------------------------------------- AC13


def _staff_rules(viz: list[dict[str, Any]]) -> dict[str, Any]:
    block = next(r for r in viz if r["rule_name"] == "rule_av_nodal_conduction_abnormality")
    return {
        "resulting_diagnoses": ["av_nodal_conduction_abnormality"],
        "satisfied_rules": ["rule_av_nodal_conduction_abnormality"],
        "trace": {"rules": [block]},
    }


SPEC = PositiveSpec(diagnosis_names=["av_nodal_conduction_abnormality"])


def test_ac13_only_truthy_beats_are_detections():
    events = detections_from_rules(_staff_rules(_viz()), SPEC)
    pr = [e for e in events if e["symptom"] == "av_nodal_pr_prolongation"]
    assert [(e["beat_id"], e["sample"]) for e in pr] == [(9, 7138)]


def test_ac13_unattributed_trigger_is_one_detection_without_beat_id():
    viz = _viz()
    block = next(r for r in viz if r["rule_name"] == "rule_av_nodal_conduction_abnormality")
    for trace in _traces([block]):
        trace.pop("beat_ids", None)
    events = detections_from_rules(_staff_rules(viz), SPEC)
    pr = [e for e in events if e["symptom"] == "av_nodal_pr_prolongation"]
    assert len(pr) == 1 and pr[0]["beat_id"] is None
