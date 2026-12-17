"""Measurement rows come from delineation, not rule traces (STA-356)."""

from __future__ import annotations

from pathlib import Path

import hashlib
import networkx as nx
import numpy as np
import pytest

from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from symptom_detection.delineation_cache import cached_entry_for_signal
from reasoning.report_measurements import (
    NOT_COMPUTED,
    CUTOFF_NEEDS_SOURCE,
    STATUS_ABNORMAL,
    STATUS_NEEDS_SOURCE,
    STATUS_NOT_ASSESSED,
    collect_measurement_rows,
    render_within_normal_limits_line,
    resolve_report_waveform,
)
from symptom_detection.delineation_cache import (
    CACHE,
    SignalDelineationCache,
    clear_cache,
    get_cache,
    save_cache,
)
from symptom_detection.delineation_runtime import DEFAULT_DELINEATOR as DEFAULT_DELINEATION_STRATEGY
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.report_metrics import SINUS_RHYTHM_LABEL
from tests.reasoning.test_read_tools import _beats as _index_beats
from tests.reasoning.test_read_tools import _documents, _ecg_rule, _labels


FS = 500
BEAT_LEN = 500
QRS_ONSET = 180
QRS_OFFSET = 220
R_PEAK = 200
P_ONSET = 80
T_OFFSET = 380
N_BEATS = 4


def _fiducials(shift: int) -> dict[str, int]:
    return {
        "P_onsets": P_ONSET + shift,
        "P_peaks": P_ONSET + 20 + shift,
        "R_onsets": QRS_ONSET + shift,
        "R_peaks": R_PEAK + shift,
        "R_offsets": QRS_OFFSET + shift,
        "T_offsets": T_OFFSET + shift,
    }


def _heartbeats() -> list[HeartbeatRecord]:
    beats: list[HeartbeatRecord] = []
    for index in range(N_BEATS):
        shift = index * BEAT_LEN
        feats = _fiducials(shift)
        beats.append(
            HeartbeatRecord(
                beat_id=index,
                boundary=BeatBoundary(shift, shift + BEAT_LEN),
                leads={"I": dict(feats), "II": dict(feats), "aVF": dict(feats)},
            )
        )
    return beats


def _signal(*, i_sign: float = 1.0, avf_sign: float = 1.0) -> dict:
    n = N_BEATS * BEAT_LEN
    lead_i = np.zeros(n, dtype=float)
    lead_avf = np.zeros(n, dtype=float)
    lead_ii = np.zeros(n, dtype=float)
    for index in range(N_BEATS):
        shift = index * BEAT_LEN
        start = QRS_ONSET + shift
        stop = QRS_OFFSET + shift + 1
        lead_i[start:stop] = i_sign
        lead_avf[start:stop] = avf_sign
        lead_ii[start:stop] = 1.0
    return {
        "sampling_rate": FS,
        "channels": {"I": lead_i, "II": lead_ii, "aVF": lead_avf},
    }


def _st_only_case() -> dict:
    """Case whose rules never mention QRS_duration."""
    graph = nx.DiGraph()
    graph.add_node("ST_deviation_J_point_lead_V3", type="ECG")
    graph.add_node("QRS_duration", type="ECG")
    graph.add_node("pathological_q_wave_duration", type="derived")
    graph.add_node("stemi_rule", type="Rule", formula="ST_deviation_J_point_lead_V3 >= 1")
    graph.add_node("STEMI", type="Diagnosis", Name="STEMI")
    graph.add_edge("ST_deviation_J_point_lead_V3", "stemi_rule", relationship="triggers")
    graph.add_edge("stemi_rule", "STEMI", relationship="results_in")
    visualization = [
        _ecg_rule(
            "stemi_rule",
            "STEMI",
            feature="ST_deviation_J_point_lead_V3",
            formula="ST_deviation_J_point_lead_V3 >= 1",
            satisfied=True,
            values=[2.0] * N_BEATS,
            flags=[True] * N_BEATS,
            n=N_BEATS,
        ),
    ]
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=_index_beats(N_BEATS),
        labels=_labels(),
        documents=_documents(),
        signal_id="uploaded:sta356/no-qrs-rule",
    )
    return attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=_index_beats(N_BEATS),
        labels=_labels(),
        documents=_documents(),
    )


def _by_id(rows: list[dict]) -> dict[str, dict]:
    return {str(row["id"]): row for row in rows}


def test_qrs_row_is_numeric_when_rules_never_reference_qrs():
    case = _st_only_case()
    features = (case.get("reads") or {}).get("features") or {}
    assert not any("qrs" in str(key).lower() for key in features)
    rows = collect_measurement_rows(case, signal=_signal(), heartbeats=_heartbeats())
    qrs = _by_id(rows)["QRS"]
    assert qrs["value"] == 80.0
    assert qrs["status"] == "normal"
    assert qrs["display"] == "80"


def test_axis_and_rhythm_from_synthetic_normal_delineation():
    rows = _by_id(collect_measurement_rows({}, signal=_signal(), heartbeats=_heartbeats()))
    assert rows["axis"]["value"] == 45.0
    assert rows["axis"]["status"] == "normal"
    assert rows["rhythm"]["display"] == SINUS_RHYTHM_LABEL
    assert rows["rhythm"]["status"] == "normal"
    assert rows["rhythm"]["p_before_each_qrs"] is True
    assert rows["rhythm"]["rr_regular"] is True
    assert rows["rate"]["value"] == 60.0
    assert rows["PR"]["value"] == 200.0


def test_rate_row_is_once_not_per_lead():
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    beats: list[HeartbeatRecord] = []
    for index in range(N_BEATS):
        shift = index * BEAT_LEN
        feats = _fiducials(shift)
        beats.append(
            HeartbeatRecord(
                beat_id=index,
                boundary=BeatBoundary(shift, shift + BEAT_LEN),
                leads={lead: dict(feats) for lead in leads},
            )
        )
    base = _signal()
    channels = dict(base["channels"])
    for lead in leads:
        channels.setdefault(lead, channels["II"])
    rows = collect_measurement_rows({}, signal={**base, "channels": channels}, heartbeats=beats)
    rate_rows = [row for row in rows if row["id"] == "rate"]
    assert len(rate_rows) == 1
    rate = rate_rows[0]
    assert rate["value"] == 60.0
    assert rate["leads"] == []
    assert rate["n"] == 1


def test_left_axis_from_synthetic_delineation():
    rows = _by_id(
        collect_measurement_rows(
            {},
            signal=_signal(i_sign=1.0, avf_sign=-1.0),
            heartbeats=_heartbeats(),
        )
    )
    assert rows["axis"]["value"] == -45.0
    assert rows["axis"]["status"] == "abnormal"


def test_missing_waveform_is_not_computed_by_the_pipeline():
    rows = _by_id(collect_measurement_rows({"reads": {"features": {}}}))
    assert list(rows) == ["rate", "rhythm", "PR", "QRS", "QT", "QTc", "axis"]
    for row in rows.values():
        assert row["status"] == "not_computed"
        assert row["display"] == "delineation not recorded"


def test_collect_uses_cached_delineation_not_rule_traces(monkeypatch):
    signal = _signal()
    beats = _heartbeats()
    signal_id = "uploaded:sta356/cached-delineation"
    entry = get_cache(signal_id, "NeurokitDwt")
    entry.beats = list(beats)
    monkeypatch.setattr(
        "reasoning.report_measurements._load_signal_for_case",
        lambda _sid: signal,
    )
    case = _st_only_case()
    case["recording"] = {
        "signal_id": signal_id,
        "window_start_s": 0.0,
        "window_end_s": float(N_BEATS * BEAT_LEN) / FS,
    }
    case["signal_id"] = signal_id
    case["delineation_strategy"] = "NeurokitDwt"
    case["delineator_identity_digest"] = entry.identity_digest
    rows = _by_id(collect_measurement_rows(case))
    assert rows["QRS"]["value"] == 80.0
    assert rows["axis"]["value"] == 45.0
    assert rows["rhythm"]["display"] == SINUS_RHYTHM_LABEL


def _beats_missing_p_on_rhythm_lead(*, fallback: str = "") -> list[HeartbeatRecord]:
    beats = _heartbeats()
    out: list[HeartbeatRecord] = []
    for index, beat in enumerate(beats):
        leads = {name: dict(feats) for name, feats in beat.leads.items()}
        if index == 0:
            for key in ("P_onsets", "P_peaks"):
                leads["II"].pop(key, None)
        out.append(
            HeartbeatRecord(
                beat_id=beat.beat_id,
                boundary=beat.boundary,
                leads=leads,
                baseline_fallback=fallback,
            )
        )
    return out


def test_rhythm_row_does_not_call_openecg_p_miss_abnormal():
    beats = _beats_missing_p_on_rhythm_lead(fallback="qrs_onset")
    # Drop P on every lead of beat 0 so only the QRS-onset fallback explains the miss.
    for lead in beats[0].leads.values():
        lead.pop("P_onsets", None)
        lead.pop("P_peaks", None)
    rows = _by_id(collect_measurement_rows({}, signal=_signal(), heartbeats=beats))
    rhythm = rows["rhythm"]
    assert rhythm["status"] == STATUS_NOT_ASSESSED
    assert "P not detected on 1 of 4 beats" in rhythm["display"]
    assert "delineator" in rhythm["display"]
    assert "baseline_fallback=qrs_onset" in rhythm["display"]
    assert "OpenEcg" not in rhythm["display"]
    line = render_within_normal_limits_line(list(rows.values()))
    assert "Not assessed:" in line
    assert "rhythm" in line


def test_rhythm_row_other_lead_p_is_not_detected_not_absent():
    rows = _by_id(
        collect_measurement_rows({}, signal=_signal(), heartbeats=_beats_missing_p_on_rhythm_lead())
    )
    rhythm = rows["rhythm"]
    assert rhythm["status"] == STATUS_NOT_ASSESSED
    assert "P not detected on 1 of 4 beats" in rhythm["display"]
    assert "other leads" in rhythm["display"]


def test_rhythm_row_true_p_absence_stays_abnormal():
    beats: list[HeartbeatRecord] = []
    for index in range(N_BEATS):
        shift = index * BEAT_LEN
        feats = {
            "R_onsets": QRS_ONSET + shift,
            "R_peaks": R_PEAK + shift,
            "R_offsets": QRS_OFFSET + shift,
            "T_offsets": T_OFFSET + shift,
        }
        beats.append(
            HeartbeatRecord(
                beat_id=index,
                boundary=BeatBoundary(shift, shift + BEAT_LEN),
                leads={"I": dict(feats), "II": dict(feats), "aVF": dict(feats)},
            )
        )
    rows = _by_id(collect_measurement_rows({}, signal=_signal(), heartbeats=beats))
    rhythm = rows["rhythm"]
    assert rhythm["status"] == STATUS_ABNORMAL
    assert rhythm["display"] == "regular; P absent"


def test_qtc_450_5_needs_a_source_not_abnormal(monkeypatch):
    real = __import__("symptom_detection.ecg_features", fromlist=["compute_ecg_metrics"]).compute_ecg_metrics

    def wrapped(waveform, beats, requested):
        results = real(waveform, beats, requested)
        for lead, name in requested:
            if name == "qtc_bazett":
                results[(lead, name)] = {"number": [450.5, 450.5, 450.5]}
        return results

    monkeypatch.setattr("reasoning.report_measurements.compute_ecg_metrics", wrapped)
    rows = _by_id(collect_measurement_rows({}, signal=_signal(), heartbeats=_heartbeats()))
    qtc = rows["QTc"]
    assert qtc["status"] == STATUS_NEEDS_SOURCE
    assert qtc["value"] == 450.5
    assert CUTOFF_NEEDS_SOURCE in qtc["display"]
    assert qtc["cutoff"] is None
    assert qtc["cutoff_note"] == CUTOFF_NEEDS_SOURCE


STA371_SIGNAL_ID = "uploaded:sta371/content-hash"
STA371_CONTENT_HASH = "sh1:" + hashlib.sha256(STA371_SIGNAL_ID.encode("utf-8")).hexdigest()
STA371_SOURCE_MTIME = 2.0
STA371_N_SAMPLES = N_BEATS * BEAT_LEN


@pytest.fixture
def sta371_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import symptom_detection.delineation_cache as delin_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delineation_cache")
    clear_cache()
    yield
    clear_cache()


def _sta371_delineation_entry() -> SignalDelineationCache:
    return SignalDelineationCache(
        covered_ranges=[(0, STA371_N_SAMPLES)],
        beats=_heartbeats(),
        source_mtime=STA371_SOURCE_MTIME,
        n_samples=STA371_N_SAMPLES,
        used_strategy=DEFAULT_DELINEATION_STRATEGY,
    )


def test_get_cache_zero_mtime_does_not_wipe_content_hash_entry(sta371_cache_dir):
    entry = _sta371_delineation_entry()
    save_cache(
        STA371_SIGNAL_ID,
        DEFAULT_DELINEATION_STRATEGY,
        entry,
        content_hash=STA371_CONTENT_HASH,
    )
    assert all(str(key[0]) != STA371_SIGNAL_ID for key in CACHE)

    loaded = get_cache(
        STA371_SIGNAL_ID,
        DEFAULT_DELINEATION_STRATEGY,
        0.0,
        STA371_N_SAMPLES,
        content_hash=STA371_CONTENT_HASH,
    )
    assert len(loaded.beats) == N_BEATS
    assert loaded.beats[0].leads["I"]["R_peaks"] == R_PEAK


def test_any_delineation_resolves_content_hash_key(sta371_cache_dir):
    save_cache(
        STA371_SIGNAL_ID,
        DEFAULT_DELINEATION_STRATEGY,
        _sta371_delineation_entry(),
        content_hash=STA371_CONTENT_HASH,
    )
    found = cached_entry_for_signal(STA371_SIGNAL_ID)
    assert found is not None
    assert len(found.beats) == N_BEATS


def test_report_resolves_disk_delineation_when_memory_empty(sta371_cache_dir, monkeypatch):
    stored = _sta371_delineation_entry()
    save_cache(
        STA371_SIGNAL_ID,
        DEFAULT_DELINEATION_STRATEGY,
        stored,
        content_hash=STA371_CONTENT_HASH,
    )
    recorded_digest = stored.identity_digest
    CACHE.clear()
    signal = _signal()
    monkeypatch.setattr(
        "reasoning.report_measurements._load_signal_for_case",
        lambda _sid: signal,
    )
    case = _st_only_case()
    case["recording"] = {
        "signal_id": STA371_SIGNAL_ID,
        "window_start_s": 0.0,
        "window_end_s": float(STA371_N_SAMPLES) / FS,
    }
    case["signal_id"] = STA371_SIGNAL_ID
    case["delineation_strategy"] = DEFAULT_DELINEATION_STRATEGY
    case["delineator_identity_digest"] = recorded_digest

    resolved_signal, resolved_beats = resolve_report_waveform(case)
    assert resolved_signal is not None
    assert len(resolved_beats) == N_BEATS

    rows = _by_id(collect_measurement_rows(case))
    assert rows["QRS"]["display"] != NOT_COMPUTED
    assert rows["QRS"]["value"] == 80.0
    assert rows["axis"]["value"] == 45.0
