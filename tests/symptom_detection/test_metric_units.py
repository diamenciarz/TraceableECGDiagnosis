"""Builtin metric units live in one place (STA-372)."""

from symptom_detection.ecg_features import unit_for_feature


def test_st_feature_unit_is_mm():
    assert unit_for_feature("ST_deviation_J_point_lead_V1") == "mm"
    assert unit_for_feature("ST_deviation_60ms_lead_V2") == "mm"


def test_interval_and_qtc_units_are_ms():
    assert unit_for_feature("qrs_duration") == "ms"
    assert unit_for_feature("QRS_duration_lead_V1") == "ms"
    assert unit_for_feature("qtc_bazett") == "ms"
    assert unit_for_feature("QTc_Bazett") == "ms"


def test_unknown_feature_has_empty_unit():
    assert unit_for_feature("not_a_metric") == ""
