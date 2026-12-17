"""Physiologic plausibility bands on report measurements (STA-357)."""

from __future__ import annotations

import pytest

from reasoning.report_measurements import (
    STATUS_IMPLAUSIBLE,
    STATUS_NEEDS_SOURCE,
    collect_measurement_rows,
    render_within_normal_limits_line,
)
from tests.reasoning.test_report_measurements import _by_id, _heartbeats, _signal


def _patch_metric(monkeypatch: pytest.MonkeyPatch, metric: str, value: float) -> None:
    real = __import__(
        "symptom_detection.ecg_features",
        fromlist=["compute_ecg_metrics"],
    ).compute_ecg_metrics

    def wrapped(waveform, beats, requested):
        results = real(waveform, beats, requested)
        for lead, name in requested:
            if name == metric:
                results[(lead, name)] = {"number": [value, value, value]}
        return results

    monkeypatch.setattr("reasoning.report_measurements.compute_ecg_metrics", wrapped)


def _rows(monkeypatch: pytest.MonkeyPatch, metric: str, value: float) -> dict[str, dict]:
    _patch_metric(monkeypatch, metric, value)
    return _by_id(collect_measurement_rows({}, signal=_signal(), heartbeats=_heartbeats()))


def test_qtc_21_ms_is_implausible_not_normal(monkeypatch):
    rows = _rows(monkeypatch, "qtc_bazett", 21.0)
    qtc = rows["QTc"]
    assert qtc["status"] == STATUS_IMPLAUSIBLE
    assert qtc["value"] == 21.0
    line = render_within_normal_limits_line(list(rows.values()))
    assert "QTc" not in line.split("Within normal limits:")[1].split("Measurement problems")[0]
    assert "QTc 21 ms (implausible)" in line


def test_qtc_420_ms_needs_a_cited_cutoff(monkeypatch):
    rows = _rows(monkeypatch, "qtc_bazett", 420.0)
    assert rows["QTc"]["status"] == STATUS_NEEDS_SOURCE
    line = render_within_normal_limits_line(list(rows.values()))
    assert "QTc" not in line.split("Within normal limits:")[1].split(".")[0]
    assert "Cut-off needs a source: QTc" in line
    assert "Measurement problems" not in line


def test_heart_rate_10_bpm_is_implausible(monkeypatch):
    assert _rows(monkeypatch, "heart_rate", 10.0)["rate"]["status"] == STATUS_IMPLAUSIBLE


def test_pr_10_ms_is_implausible(monkeypatch):
    assert _rows(monkeypatch, "pr_interval", 10.0)["PR"]["status"] == STATUS_IMPLAUSIBLE


def test_qrs_10_ms_is_implausible(monkeypatch):
    assert _rows(monkeypatch, "qrs_duration", 10.0)["QRS"]["status"] == STATUS_IMPLAUSIBLE


def test_qt_100_ms_is_implausible(monkeypatch):
    assert _rows(monkeypatch, "qt_interval", 100.0)["QT"]["status"] == STATUS_IMPLAUSIBLE
