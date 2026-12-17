"""STA-475 D13 / AC17: the report's implausible status uses its own engineering bounds."""

from __future__ import annotations

import pytest

from reasoning import report_measurements as rm
from reasoning.report_measurements import (
    MEASUREMENT_SPECS,
    STATUS_IMPLAUSIBLE,
    build_measurement_sections,
    collect_measurement_rows,
    value_in_plausible_range,
)
from tests.reasoning.test_report_measurements import _by_id, _heartbeats, _signal
from tests.reasoning.test_sta357_implausible_measurements import _patch_metric


def _status(monkeypatch, metric: str, spec_id: str, value: float) -> str:
    _patch_metric(monkeypatch, metric, value)
    rows = _by_id(collect_measurement_rows({}, signal=_signal(), heartbeats=_heartbeats()))
    return rows[spec_id]["status"]


PINS = [
    ("pr_interval", "PR", 704.0),
    ("qtc_bazett", "QTc", 816.0),
    ("qrs_duration", "QRS", 250.0),
    ("heart_rate", "rate", 25.0),
]


@pytest.mark.parametrize("metric,spec_id,value", PINS)
def test_rare_but_real_values_are_not_implausible(monkeypatch, metric, spec_id, value):
    assert _status(monkeypatch, metric, spec_id, value) != STATUS_IMPLAUSIBLE


@pytest.mark.parametrize("metric,spec_id,value", PINS)
def test_mutant_restoring_plaus_values_turns_the_pins_red(monkeypatch, metric, spec_id, value):
    """Mutant: the report status reads today's plaus_* values again."""
    today = {
        str(spec["id"]): (spec.get("plaus_low"), spec.get("plaus_high"))
        for spec in MEASUREMENT_SPECS
        if spec.get("plaus_low") is not None or spec.get("plaus_high") is not None
    }
    monkeypatch.setattr(rm, "REPORT_IMPOSSIBLE_BOUNDS", today)
    assert _status(monkeypatch, metric, spec_id, value) == STATUS_IMPLAUSIBLE


@pytest.mark.parametrize(
    "metric,spec_id,value",
    [
        ("heart_rate", "rate", 10.0),
        ("heart_rate", "rate", 300.0),
        ("pr_interval", "PR", 10.0),
        ("pr_interval", "PR", 1200.0),
        ("qrs_duration", "QRS", 10.0),
        ("qrs_duration", "QRS", 450.0),
        ("qtc_bazett", "QTc", 950.0),
        ("qt_interval", "QT", 1100.0),
    ],
)
def test_values_beyond_the_margin_are_still_implausible(monkeypatch, metric, spec_id, value):
    assert _status(monkeypatch, metric, spec_id, value) == STATUS_IMPLAUSIBLE


def test_pins_hold_through_build_measurement_sections(monkeypatch):
    _patch_metric(monkeypatch, "pr_interval", 704.0)
    wnl, measurements = build_measurement_sections({}, beats=3, signal=_signal(), heartbeats=_heartbeats())
    pr = next(item for item in measurements["items"] if item["id"] == "PR")
    assert pr["status"] != STATUS_IMPLAUSIBLE
    assert "implausible" not in wnl["body"].lower().split("pr")[-1][:40]


def test_plaus_keys_and_helper_are_untouched():
    by_id = {str(spec["id"]): spec for spec in MEASUREMENT_SPECS}
    assert (by_id["PR"]["plaus_low"], by_id["PR"]["plaus_high"]) == (80.0, 500.0)
    assert (by_id["QRS"]["plaus_low"], by_id["QRS"]["plaus_high"]) == (40.0, 200.0)
    assert (by_id["QTc"]["plaus_low"], by_id["QTc"]["plaus_high"]) == (250.0, 600.0)
    assert (by_id["rate"]["plaus_low"], by_id["rate"]["plaus_high"]) == (30.0, 200.0)
    assert (by_id["QT"]["plaus_low"], by_id["QT"]["plaus_high"]) == (200.0, 600.0)
    assert value_in_plausible_range(704.0, by_id["PR"]) is False
    assert value_in_plausible_range(25.0, by_id["rate"]) is False


def test_report_constants_are_labelled_engineering():
    import inspect

    source = inspect.getsource(rm)
    block = source.split("REPORT_HR_FLOOR_BPM")[0].rsplit("Report-only", 1)[1]
    assert "ENGINEERING" in block and "margin above reported clinical extremes" in block
    assert "physiological fact" in block  # stated only to say it is not one
    assert (rm.REPORT_HR_FLOOR_BPM, rm.REPORT_PR_HIGH_MS, rm.REPORT_QRS_HIGH_MS) == (15.0, 1000.0, 400.0)
    assert (rm.REPORT_QTC_HIGH_MS, rm.REPORT_QT_ABSOLUTE_CAP_MS) == (900.0, 1000.0)
