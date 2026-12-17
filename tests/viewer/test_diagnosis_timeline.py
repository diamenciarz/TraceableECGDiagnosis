from symptom_detection.delineation_cache import SignalDelineationCache
from reasoning.diagnosis_timeline import (
    apply_timeline_delta,
    build_diagnosis_timeline,
    feature_trend,
    snapshot_windows,
    timeline_delta,
)
from app.reasoning_cache import DiagnosisReasoning, ReasoningCacheEntry
from symptom_detection.rule_cache import GraphRuleStore
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord


def _beat(beat_id: int, start: int, end: int, r_peak: int) -> HeartbeatRecord:
    return HeartbeatRecord(beat_id, BeatBoundary(start, end), {"II": {"R_peaks": r_peak}})


def _rule(name: str, diagnosis: str, *, peaks_ordinals: list[int], values: list[bool]) -> dict:
    return {
        "rule_name": name,
        "satisfied": any(values),
        "resulting_diagnoses": [diagnosis],
        "triggered_symptoms": [
            {
                "node_name": f"{name}_sym",
                "value": values,
                "beat_ids": peaks_ordinals,
                "indexes": {"kind": "points", "points": peaks_ordinals, "ranges": []},
                "components": [],
            }
        ],
    }


def test_non_slot_snapshot_keys_are_skipped():
    store = GraphRuleStore("Graph.graphml", 1.0)
    store.snapshots["200,600"] = {"rules": {"visualization": []}, "r_peaks": [200, 600]}
    store.store(0, {"visualization": []}, 0, 800, [200])
    assert snapshot_windows(store) == [([200], [])]


def test_two_windows_with_gap_are_unknown_in_the_middle():
    delineation = SignalDelineationCache(n_samples=2000)
    delineation.add_beats(
        [
            _beat(0, 0, 400, 200),
            _beat(1, 400, 800, 600),
            _beat(2, 800, 1200, 1000),
            _beat(3, 1200, 1600, 1400),
        ],
        0,
        1600,
    )
    store = GraphRuleStore("Graph.graphml", 1.0)
    store.store(
        0,
        {
            "visualization": [
                _rule("stemi", "STEMI", peaks_ordinals=[0, 1], values=[True, False]),
            ]
        },
        0,
        800,
        [200, 600],
    )
    store.store(
        1,
        {
            "visualization": [
                _rule("stemi", "STEMI", peaks_ordinals=[0], values=[True]),
            ]
        },
        1200,
        1600,
        [1400],
    )

    payload = build_diagnosis_timeline(
        n_samples=2000,
        delineation=delineation,
        rule_store=store,
        ranking=[{"name": "STEMI", "active": True}],
    )
    assert payload["cached_ranges"] == [
        {"start_sample": 0, "end_sample": 800},
        {"start_sample": 1200, "end_sample": 1600},
    ]
    values = payload["values"]["STEMI"]
    assert values == [True, False, None, True]
    assert [beat["r_peak"] for beat in payload["heartbeats"]] == [200, 600, 1000, 1400]


def test_false_beat_is_not_marked_present_when_child_metrics_are_nonzero():
    delineation = SignalDelineationCache(n_samples=2200)
    beats = [_beat(index, index * 200, (index + 1) * 200, index * 200 + 100) for index in range(11)]
    delineation.add_beats(beats, 0, 2200)
    peaks = [index * 200 + 100 for index in range(11)]
    store = GraphRuleStore("Graph.graphml", 1.0)
    values = [True] * 10 + [False]
    store.store(
        0,
        {
            "visualization": [
                {
                    "rule_name": "stemi",
                    "satisfied": True,
                    "resulting_diagnoses": ["STEMI"],
                    "value": values,
                    "beat_ids": list(range(11)),
                    "triggered_symptoms": [
                        {
                            "node_name": "ste_metric",
                            "value": [0.12] * 11,
                            "beat_ids": list(range(11)),
                            "components": [],
                        }
                    ],
                }
            ]
        },
        0,
        2200,
        peaks,
    )
    payload = build_diagnosis_timeline(n_samples=2200, delineation=delineation, rule_store=store)
    assert payload["values"]["STEMI"] == values
    assert payload["values"]["STEMI"].count(True) == 10
    assert payload["values"]["STEMI"][-1] is False


def test_unsatisfied_rule_is_present_but_false():
    delineation = SignalDelineationCache(n_samples=800)
    delineation.add_beats([_beat(0, 0, 400, 200)], 0, 400)
    store = GraphRuleStore("Graph.graphml", 1.0)
    store.store(
        0,
        {
            "visualization": [
                _rule("nstemi", "NSTEMI", peaks_ordinals=[0], values=[False]),
            ]
        },
        0,
        400,
        [200],
    )
    payload = build_diagnosis_timeline(n_samples=800, delineation=delineation, rule_store=store)
    assert payload["values"]["NSTEMI"] == [False]


def test_reasoning_overlay_wins_on_covered_peaks():
    delineation = SignalDelineationCache(n_samples=800)
    delineation.add_beats(
        [
            _beat(0, 0, 400, 200),
            _beat(1, 400, 800, 600),
        ],
        0,
        800,
    )
    store = GraphRuleStore("Graph.graphml", 1.0)
    store.store(
        0,
        {
            "visualization": [
                _rule("stemi", "STEMI", peaks_ordinals=[0, 1], values=[True, True]),
            ]
        },
        0,
        800,
        [200, 600],
    )
    reasoning = ReasoningCacheEntry(
        order=["STEMI"],
        diagnoses={"STEMI": DiagnosisReasoning(active_r_peaks=[600])},
        covered_r_peaks=[200, 600],
    )
    payload = build_diagnosis_timeline(
        n_samples=800,
        delineation=delineation,
        rule_store=store,
        reasoning=reasoning,
    )
    assert payload["values"]["STEMI"] == [False, True]


def test_feature_trend_spans_cached_windows_and_marks_the_gap():
    delineation = SignalDelineationCache(n_samples=1600)
    delineation.add_beats(
        [
            _beat(0, 0, 400, 200),
            _beat(1, 400, 800, 600),
            _beat(2, 800, 1200, 1000),
            _beat(3, 1200, 1600, 1400),
        ],
        0,
        1600,
    )
    store = GraphRuleStore("Graph.graphml", 1.0)
    feature = "ST_deviation_J_point_lead_V2"
    store.store(
        0,
        {
            "visualization": [
                {
                    "rule_name": "stemi",
                    "satisfied": True,
                    "resulting_diagnoses": ["STEMI"],
                    "triggered_symptoms": [
                        {"node_name": feature, "value": [0.1, 0.2], "beat_ids": [0, 1], "components": []},
                    ],
                }
            ]
        },
        0,
        800,
        [200, 600],
    )
    store.store(
        1,
        {
            "visualization": [
                {
                    "rule_name": "stemi",
                    "satisfied": True,
                    "resulting_diagnoses": ["STEMI"],
                    "triggered_symptoms": [
                        {"node_name": feature, "value": [0.4], "beat_ids": [0], "components": []},
                    ],
                }
            ]
        },
        1200,
        1600,
        [1400],
    )
    payload = feature_trend(feature, "all", rule_store=store, delineation=delineation)
    assert payload["ok"] is True
    points = {
        (beat["r_peak"], beat["value"])
        for window in payload["windows"]
        for beat in window["beats"]
    }
    assert points == {(200, 0.1), (600, 0.2), (1000, None), (1400, 0.4)}
    later = feature_trend(feature, "windows:1", rule_store=store, delineation=delineation)
    later_points = {
        (beat["r_peak"], beat["value"])
        for window in later["windows"]
        for beat in window["beats"]
    }
    assert later_points == {(1400, 0.4)}
    span = feature_trend(feature, "1", rule_store=store, delineation=delineation)
    span_points = {
        (beat["r_peak"], beat["value"])
        for window in span["windows"]
        for beat in window["beats"]
    }
    assert span_points == {(600, 0.2)}
    rejected = feature_trend(feature, "samples:1000-1600", rule_store=store, delineation=delineation)
    assert rejected["ok"] is False
    assert "samples:1000-1600" in rejected["error"]
    assert "2-8" in rejected["error"]
    assert "windows:0-1" in rejected["error"]
    assert "all" in rejected["error"]
    assert "0-3" in rejected["error"]
    missing = feature_trend("missing_feature", "all", rule_store=store)
    assert missing["ok"] is False
    assert feature in missing["error"]
    assert set(store.snapshots) == {"0", "1"}


def _timeline(beats: list[dict], n_samples: int) -> dict:
    return {
        "n_samples": n_samples,
        "diagnoses": [{"name": "STEMI", "kind": "boolean"}],
        "heartbeats": beats,
        "values": {"STEMI": [True] * len(beats)},
        "cached_ranges": [{"start_sample": 0, "end_sample": n_samples}],
    }


def test_timeline_delta_keeps_a_shared_prefix_and_splices_a_changed_tail():
    first = {"start_sample": 0, "end_sample": 20, "r_peak": 10}
    tail = {"start_sample": 20, "end_sample": 40, "r_peak": 30}
    previous = _timeline([first, tail], 40)
    extended = _timeline([first, tail, {"start_sample": 40, "end_sample": 60, "r_peak": 50}], 60)
    appended = timeline_delta(previous, extended)
    assert appended["kind"] == "splice"
    assert appended["keep"] == 2
    assert appended["heartbeats_added"] == [{"start_sample": 40, "end_sample": 60, "r_peak": 50}]
    assert apply_timeline_delta(previous, appended)["heartbeats"] == extended["heartbeats"]

    changed_tail = _timeline([first, {"start_sample": 22, "end_sample": 42, "r_peak": 31}], 50)
    spliced = timeline_delta(previous, changed_tail)
    assert spliced["keep"] == 1
    assert spliced["heartbeats_added"] == changed_tail["heartbeats"][1:]
    applied = apply_timeline_delta(previous, spliced)
    assert applied["heartbeats"] == changed_tail["heartbeats"]
    assert applied["values"]["STEMI"] == [True, True]

    replaced = timeline_delta(previous, _timeline([{"start_sample": 5, "end_sample": 15, "r_peak": 8}], 20))
    assert replaced["keep"] == 0
    assert apply_timeline_delta(previous, replaced)["heartbeats"] == replaced["heartbeats_added"]
