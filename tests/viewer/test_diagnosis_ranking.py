from reasoning.diagnosis_ranking import (
    expand_ranking_with_names,
    rank_diagnoses,
    rule_index_fraction,
    rule_truthy_beats,
)


def _rule(name: str, diagnosis: str, *, beats: list[int], values: list[bool]) -> dict:
    return {
        "rule_name": name,
        "satisfied": any(values),
        "resulting_diagnoses": [diagnosis],
        "triggered_symptoms": [
            {
                "node_name": f"{name}_sym",
                "value": values,
                "beat_ids": beats,
                "indexes": {"kind": "points", "points": beats, "ranges": []},
                "components": [],
            }
        ],
    }


def test_concurrent_same_beat_outranks_spread_rules():
    visualization = [
        _rule("a1", "A", beats=[1, 2, 3], values=[True, False, False]),
        _rule("a2", "A", beats=[1, 2, 3], values=[True, False, False]),
        _rule("b1", "B", beats=[1], values=[True]),
        _rule("b2", "B", beats=[2], values=[True]),
        _rule("b3", "B", beats=[3], values=[True]),
    ]
    ranked = rank_diagnoses(visualization)
    assert [item["name"] for item in ranked] == ["A", "B"]
    assert ranked[0]["concurrent_support"] == 2
    assert ranked[1]["concurrent_support"] == 1


def test_range_pair_indexes_do_not_crash_ranking():
    visualization = [
        {
            "rule_name": "range_rule",
            "satisfied": True,
            "resulting_diagnoses": ["STEMI"],
            "triggered_symptoms": [
                {
                    "node_name": "wide_qrs",
                    "value": [True],
                    "beat_ids": [0],
                    "indexes": [[10, 40]],
                    "components": [],
                }
            ],
        }
    ]
    ranked = rank_diagnoses(visualization)
    assert ranked[0]["name"] == "STEMI"
    assert ranked[0]["active"] is True


def test_index_fraction_tiebreak():
    visualization = [
        _rule("hi", "High", beats=[0, 1, 2, 3, 4, 5, 6, 7], values=[True] * 7 + [False]),
        _rule("lo", "Low", beats=[0, 1, 2, 3, 4, 5, 6], values=[True] + [False] * 6),
    ]
    ranked = rank_diagnoses(visualization)
    assert [item["name"] for item in ranked] == ["High", "Low"]
    assert ranked[0]["index_fraction"] == 7 / 8
    assert ranked[1]["index_fraction"] == 1 / 7


def test_rule_truthy_beats_use_rule_formula_not_child_metrics():
    rule = {
        "rule_name": "stemi",
        "satisfied": True,
        "resulting_diagnoses": ["STEMI"],
        "value": [True] * 10 + [False],
        "beat_ids": list(range(11)),
        "triggered_symptoms": [
            {
                "node_name": "j_point",
                "value": [0.2] * 11,
                "beat_ids": list(range(11)),
                "components": [
                    {
                        "node_name": "j_amp",
                        "value": [0.2] * 11,
                        "beat_ids": list(range(11)),
                        "components": [],
                    }
                ],
            }
        ],
    }
    assert rule_truthy_beats(rule) == set(range(10))
    assert rule_index_fraction(rule) == 10 / 11


def test_recording_rule_concurs_on_every_ecg_beat_and_alone_has_no_beats():
    recording = {
        "rule_name": "rule_acute_myocardial_injury",
        "satisfied": True,
        "value": True,
        "beat_ids": [],
        "resulting_diagnoses": ["Injury"],
        "triggered_symptoms": [],
    }
    ecg = _rule("stemi_rule", "Injury", beats=[0, 1, 2, 3], values=[False, False, True, True])
    ranked = rank_diagnoses([recording, ecg])
    assert ranked[0]["name"] == "Injury"
    assert ranked[0]["concurrent_support"] == 2
    assert ranked[0]["index_fraction"] == 1.0
    assert rule_truthy_beats(recording) == set()
    assert rule_truthy_beats(ecg) == {2, 3}

    alone = rank_diagnoses([recording])
    assert alone[0]["concurrent_support"] == 1
    assert alone[0]["active"] is True
    assert rule_truthy_beats(recording) == set()

    false_recording = {**recording, "satisfied": False, "value": False, "resulting_diagnoses": ["Quiet"]}
    quiet = rank_diagnoses([false_recording])
    assert quiet[0]["active"] is False
    assert quiet[0]["index_fraction"] == 0.0


def test_expand_ranking_appends_unfired_qualifier_diagnoses():
    ranked = rank_diagnoses([_rule("stemi", "STEMI", beats=[0], values=[True])])
    merged = expand_ranking_with_names(ranked, ["STEMI", "MINOCA"])
    assert [item["name"] for item in merged] == ["STEMI", "MINOCA"]
    assert merged[1]["active"] is False
    assert merged[1]["rank"] == 1
