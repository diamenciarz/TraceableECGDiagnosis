"""Troponin lab derivation edges. 14 ng/L is a fixture value, never a default."""

from __future__ import annotations

from symptom_detection.lab_derivations import NOT_DERIVED, derive_troponin_fields


def _lab(**kwargs):
    row = {
        "metric": "troponin",
        "assay": "roche-elecsys",
        "unit": "ng/L",
        "role": "post",
    }
    row.update(kwargs)
    return row


def test_equal_to_url_is_not_above_and_baseline_equal_is_normal() -> None:
    derived = derive_troponin_fields([
        _lab(value=14, url=14, role="baseline"),
        _lab(value=14, url=14, role="post"),
    ])
    assert derived["troponin_above_99th_percentile_url"] is False
    assert derived["procedural_troponin_above_url"] is False
    assert derived["normal_baseline_procedure_troponin"] is True
    assert derived["normal_baseline_cabg_troponin"] is True


def test_rise_exactly_20_percent_is_false_and_just_above_is_true() -> None:
    exact = derive_troponin_fields([
        _lab(value=100, url=14, role="baseline"),
        _lab(value=120, url=14, role="post"),
    ])
    assert exact["procedural_troponin_rise_gt_20_percent"] is False
    assert exact["cabg_troponin_rise_gt_20_percent"] is False
    assert exact["troponin_rise_gt_20_after_prior_mi"] is False
    above = derive_troponin_fields([
        _lab(value=100, url=14, role="baseline"),
        _lab(value=120.1, url=14, role="post"),
    ])
    assert above["procedural_troponin_rise_gt_20_percent"] is True
    assert above["cabg_troponin_rise_gt_20_percent"] is True
    assert above["troponin_rise_gt_20_after_prior_mi"] is True


def test_cabg_stable_exactly_20_percent_is_stable() -> None:
    exact = derive_troponin_fields([
        _lab(value=100, url=14, role="baseline"),
        _lab(value=120, url=14, role="baseline"),
    ])
    assert exact["cabg_baseline_elevated_stable_or_falling"] is True
    over = derive_troponin_fields([
        _lab(value=100, url=14, role="baseline"),
        _lab(value=120.1, url=14, role="baseline"),
    ])
    assert over["cabg_baseline_elevated_stable_or_falling"] is False


def test_type5_exactly_10x_is_false_and_above_within_48h_is_true() -> None:
    exact = derive_troponin_fields([
        _lab(value=140, url=14, role="post", hours_after_procedure=12),
    ])
    assert exact["cabg_troponin_gt_10_url"] is False
    above = derive_troponin_fields([
        _lab(value=140.1, url=14, role="post", hours_after_procedure=12),
    ])
    assert above["cabg_troponin_gt_10_url"] is True


def test_type4a_exactly_5x_is_false_and_just_above_is_true() -> None:
    exact = derive_troponin_fields([_lab(value=70, url=14, role="post")])
    assert exact["type4a_postprocedure_troponin_gt_5_url"] is False
    above = derive_troponin_fields([_lab(value=70.1, url=14, role="post")])
    assert above["type4a_postprocedure_troponin_gt_5_url"] is True


def test_arc2_35_and_70_are_inclusive() -> None:
    at_35 = derive_troponin_fields([_lab(value=35 * 14, url=14, role="post")])
    assert at_35["arc2_procedural_mi_troponin_threshold"] is True
    assert at_35["arc2_procedural_injury_troponin_threshold"] is False
    at_70 = derive_troponin_fields([_lab(value=70 * 14, url=14, role="post")])
    assert at_70["arc2_procedural_mi_troponin_threshold"] is True
    assert at_70["arc2_procedural_injury_troponin_threshold"] is True


def test_stable_or_falling_and_dynamic_fields_stay_missing() -> None:
    derived = derive_troponin_fields([
        _lab(value=100, url=14, role="baseline"),
        _lab(value=80, url=14, role="post"),
    ])
    for name in (
        "elevated_baseline_stable_or_falling",
        "stable_or_falling_troponin_after_prior_mi",
        "dynamic_troponin_rise_or_fall",
    ):
        assert name not in derived
        assert name in NOT_DERIVED


def test_ng_per_ml_is_converted_before_the_ratio() -> None:
    derived = derive_troponin_fields([
        _lab(value=0.070, unit="ng/mL", url=0.014, url_unit="ng/mL", role="post"),
    ])
    assert derived["type4a_postprocedure_troponin_gt_5_url"] is False
    just = derive_troponin_fields([
        _lab(value=0.0701, unit="ng/mL", url=0.014, url_unit="ng/mL", role="post"),
    ])
    assert just["type4a_postprocedure_troponin_gt_5_url"] is True


def test_mixed_assays_leave_the_rise_missing() -> None:
    derived = derive_troponin_fields([
        _lab(value=100, url=14, role="baseline", assay="assay-a"),
        _lab(value=200, url=14, role="post", assay="assay-b"),
    ])
    assert "procedural_troponin_rise_gt_20_percent" not in derived
    assert "cabg_troponin_rise_gt_20_percent" not in derived


def test_missing_url_is_not_filled_with_14() -> None:
    derived = derive_troponin_fields([
        _lab(value=70, role="post"),
    ])
    assert "troponin_above_99th_percentile_url" not in derived
    assert "type4a_postprocedure_troponin_gt_5_url" not in derived
    assert "procedural_troponin_above_url" not in derived
