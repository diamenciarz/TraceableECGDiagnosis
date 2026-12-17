"""STA-391: one shared delineator must not mix two calls' per-call state.

The tests call the real ``get_delineator`` and the real delineator classes.
Only the expensive inner step is stubbed. An event inside that step forces
call A's state write, then call B's, then A's read. Restoring ``self._last_consensus``
or ``self._failed_leads`` makes the matching test fail.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest

from delineation.delineation_models import OpenEcg as openecg_module
from delineation.delineation_models.neurokit_base import NeuroKitDelineator
from delineation.wave_runs import FRAME_QRS
from symptom_detection import delineation_runtime as runtime

_JOIN_S = 15.0
_RACE_WINDOW_S = 1.0
_EVENT_S = 5.0


def _copy_signal(signal: dict) -> dict:
    copied: dict[str, Any] = {
        "sampling_rate": int(signal["sampling_rate"]),
        "channels": {
            str(lead): np.array(values, dtype=float, copy=True)
            for lead, values in signal["channels"].items()
        },
    }
    metadata = signal.get("metadata")
    if isinstance(metadata, dict):
        copied["metadata"] = dict(metadata)
    return copied


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return int(number)


def _snapshot(cleaned: dict, beats: list) -> dict:
    metadata = dict(cleaned.get("metadata") or {})
    rows = []
    for beat in beats:
        leads = {}
        for lead, feats in sorted((beat.leads or {}).items()):
            leads[str(lead)] = {
                str(key): _as_int(feats[key])
                for key in sorted(feats)
            }
        rows.append({
            "beat_id": int(beat.beat_id),
            "anchor": _as_int(beat.anchor),
            "start": int(beat.boundary.start),
            "end": int(beat.boundary.end),
            "leads": leads,
        })
    violations = metadata.get("fiducial_order_violations") or {}
    return {
        "lead_status": {
            str(lead): str(status)
            for lead, status in dict(metadata.get("lead_status") or {}).items()
        },
        "delineation_status": metadata.get("delineation_status"),
        "strategy": metadata.get("delineation_strategy"),
        "violations": {str(key): int(violations[key]) for key in sorted(violations)},
        "beats": rows,
    }


def _errors(errors: list[tuple[str, BaseException]]) -> str:
    lines = []
    for tag, exc in errors:
        cause = exc.__cause__
        lines.append(f"{tag}: {type(exc).__name__}: {exc}")
        if cause is not None:
            lines.append(f"  cause: {type(cause).__name__}: {cause}")
    return "\n".join(lines)


def _join(threads: list[threading.Thread]) -> None:
    for thread in threads:
        thread.join(_JOIN_S)


def _openecg_signal(length: int, runs: list[tuple[int, int]], tag: str) -> dict:
    channels = {}
    for lead in ("II", "V5"):
        series = np.zeros(length, dtype=float)
        for start, end in runs:
            series[start : end + 1] = 1.0
        channels[lead] = series
    return {
        "sampling_rate": 500,
        "channels": channels,
        "metadata": {"tag": tag},
    }


def test_concurrent_openecg_delineate_keeps_each_consensus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two OpenEcg delineate calls share one instance and overlap on purpose.

    ``infer_lead_frame`` is stubbed so the test does not build an ONNX session.
    The event is in ``features_from_frames``, the call that sits between the
    consensus write and the read in ``delineate``. Signal A has one QRS run and
    signal B has two, so reading the other call's consensus changes the beats.
    """
    specs = {
        800: [(100, 160)],
        1200: [(200, 260), (500, 580)],
    }
    signals = {
        "A": _openecg_signal(800, specs[800], "A"),
        "B": _openecg_signal(1200, specs[1200], "B"),
    }
    real_features = openecg_module.features_from_frames
    gate = {"on": False}
    arrived = {"A": threading.Event(), "B": threading.Event()}

    def infer(series, fs, model=None):
        del fs, model
        count = int(np.asarray(series).shape[0])
        runs = specs.get(count)
        if runs is None:
            raise RuntimeError(f"OpenEcg stub saw {count} samples, expected {sorted(specs)}")
        frame = np.zeros(count, dtype=np.int16)
        for start, end in runs:
            frame[start : end + 1] = FRAME_QRS
        return frame

    def features(signal, frames, vote_leads=None, consensus=None):
        tag = str((signal.get("metadata") or {}).get("tag") or "")
        if gate["on"]:
            if tag not in arrived:
                raise RuntimeError(f"OpenEcg features call has no tag {tag!r}")
            arrived[tag].set()
            other = "B" if tag == "A" else "A"
            if not arrived[other].wait(_EVENT_S):
                raise RuntimeError(f"OpenEcg call {other} did not reach features_from_frames")
        return real_features(signal, frames, vote_leads, consensus=consensus)

    monkeypatch.setattr(openecg_module, "load_openecg_model", lambda: object())
    monkeypatch.setattr(openecg_module, "infer_lead_frame", infer)
    monkeypatch.setattr(openecg_module, "features_from_frames", features)
    runtime.reset_delineator_cache()
    threads: list[threading.Thread] = []
    try:
        delineator, name = runtime.get_delineator("OpenEcg")
        again, _again_name = runtime.get_delineator("OpenEcg")
        assert name == "OpenEcg"
        assert delineator is again
        assert isinstance(delineator, openecg_module.OpenEcgDelineator)

        expected = {}
        for tag in ("A", "B"):
            cleaned, beats = delineator.delineate(_copy_signal(signals[tag]))
            expected[tag] = _snapshot(cleaned, beats)
        assert len(expected["A"]["beats"]) == 1
        assert len(expected["B"]["beats"]) == 2
        assert expected["A"] != expected["B"]

        for event in arrived.values():
            event.clear()
        gate["on"] = True
        box: dict[str, Any] = {}
        errors: list[tuple[str, BaseException]] = []

        def run(tag: str) -> None:
            try:
                box[tag] = delineator.delineate(_copy_signal(signals[tag]))
            except BaseException as exc:
                errors.append((tag, exc))

        threads = [
            threading.Thread(target=run, args=(tag,), name=f"openecg-{tag}")
            for tag in ("A", "B")
        ]
        for thread in threads:
            thread.start()
        _join(threads)
        assert not errors, _errors(errors)
        assert set(box) == {"A", "B"}
        for tag in ("A", "B"):
            assert _snapshot(*box[tag]) == expected[tag]
    finally:
        gate["on"] = False
        for event in arrived.values():
            event.set()
        _join(threads)
        runtime.reset_delineator_cache()


def test_concurrent_neurokit_delineate_keeps_each_failed_lead(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two NeurokitDwt calls share one instance. Each plants a different failed lead.

    NeurokitDwt's own wave methods do not record a failed lead, so this runs the
    real base methods (the ones that do) on the instance ``get_delineator``
    returned. ``ecg_delineate`` is the stubbed step: the failing lead raises,
    and the other lead waits so A's write, then B's write, then A's read are
    ordered. ``ecg_findpeaks`` is stubbed only to give each signal its own R list.
    """
    from delineation.delineation_models import neurokit_base

    order = {"A": ("II", "V5"), "B": ("V5", "II")}
    fail = {"A": "II", "B": "V5"}
    peaks = {
        "A": np.array([120, 360, 600, 840], dtype=int),
        "B": np.array([80, 300, 520, 740], dtype=int),
    }
    signals = {}
    for tag, leads in order.items():
        channels = {}
        for lead in leads:
            series = np.linspace(0.0, 1.0, 900, dtype=float)
            channels[lead] = series
        signals[tag] = {"sampling_rate": 500, "channels": channels, "metadata": {"tag": tag}}

    state = threading.local()
    gate = {"on": False}
    arrived = {"A": threading.Event(), "B": threading.Event()}

    def arm(tag: str) -> None:
        state.tag = tag
        state.order = list(order[tag])
        state.fail = fail[tag]
        state.peaks_i = 0
        state.dwt_i = 0

    def fake_findpeaks(ecg_cleaned, sampling_rate=1000, method="neurokit", show=False, **kwargs):
        del ecg_cleaned, sampling_rate, method, show, kwargs
        return {"ECG_R_Peaks": np.array(peaks[state.tag], copy=True)}

    def _wave_list(rpeaks, delta: int) -> list[int]:
        return [int(peak) + delta for peak in np.asarray(rpeaks, dtype=int).ravel()]

    def fake_delineate(ecg_cleaned, rpeaks=None, sampling_rate=1000, method="dwt", show=False, **kwargs):
        del ecg_cleaned, sampling_rate, show, kwargs
        kind = str(method).lower()
        if kind in {"dwt", "discrete wavelet transform"}:
            index = state.dwt_i
            state.dwt_i += 1
            if index >= len(state.order):
                raise RuntimeError(f"{state.tag} extra dwt call {index}")
            return None, {
                "ECG_P_Onsets": _wave_list(rpeaks, -30),
                "ECG_P_Offsets": _wave_list(rpeaks, -20),
                "ECG_R_Onsets": _wave_list(rpeaks, -10),
                "ECG_R_Offsets": _wave_list(rpeaks, 10),
                "ECG_T_Onsets": _wave_list(rpeaks, 20),
                "ECG_T_Offsets": _wave_list(rpeaks, 40),
            }
        if kind not in {"peak", "peaks", "derivative", "gradient"}:
            raise RuntimeError(f"unexpected delineate method {method!r}")
        index = state.peaks_i
        state.peaks_i += 1
        if index >= len(state.order):
            raise RuntimeError(f"{state.tag} extra peaks call {index}")
        lead = state.order[index]
        if lead == state.fail:
            raise ValueError(f"planted failure on {lead}")
        if gate["on"]:
            arrived[state.tag].set()
            other = "B" if state.tag == "A" else "A"
            if not arrived[other].wait(_EVENT_S):
                raise RuntimeError(f"NeuroKit call {other} did not reach the wave barrier")
        return None, {
            "ECG_P_Peaks": _wave_list(rpeaks, -25),
            "ECG_Q_Peaks": _wave_list(rpeaks, -8),
            "ECG_S_Peaks": _wave_list(rpeaks, 8),
            "ECG_T_Peaks": _wave_list(rpeaks, 30),
        }

    monkeypatch.setattr(neurokit_base, "ecg_findpeaks", fake_findpeaks)
    monkeypatch.setattr(neurokit_base, "ecg_delineate", fake_delineate)
    runtime.reset_delineator_cache()
    threads: list[threading.Thread] = []
    try:
        delineator, name = runtime.get_delineator("NeurokitDwt")
        again, _again_name = runtime.get_delineator("NeurokitDwt")
        assert name == "NeurokitDwt"
        assert delineator is again
        assert delineator.__class__.__name__ == "NeuroKitDwtDelineator"
        monkeypatch.setattr(
            delineator,
            "_get_pqst_peaks",
            NeuroKitDelineator._get_pqst_peaks.__get__(delineator),
        )
        monkeypatch.setattr(
            delineator,
            "_get_p_offsets_s_offsets_q_onsets_t_offsets",
            NeuroKitDelineator._get_p_offsets_s_offsets_q_onsets_t_offsets.__get__(delineator),
        )

        expected = {}
        for tag in ("A", "B"):
            arm(tag)
            cleaned, beats = delineator.delineate(_copy_signal(signals[tag]))
            expected[tag] = _snapshot(cleaned, beats)
        assert expected["A"]["lead_status"] == {"II": "failed", "V5": "delineated"}
        assert expected["B"]["lead_status"] == {"V5": "failed", "II": "delineated"}
        assert expected["A"]["beats"] != expected["B"]["beats"]

        for event in arrived.values():
            event.clear()
        gate["on"] = True
        box: dict[str, Any] = {}
        errors: list[tuple[str, BaseException]] = []

        def run(tag: str) -> None:
            try:
                arm(tag)
                box[tag] = delineator.delineate(_copy_signal(signals[tag]))
            except BaseException as exc:
                errors.append((tag, exc))

        threads = [
            threading.Thread(target=run, args=(tag,), name=f"neurokit-{tag}")
            for tag in ("A", "B")
        ]
        for thread in threads:
            thread.start()
        _join(threads)
        assert not errors, _errors(errors)
        assert set(box) == {"A", "B"}
        for tag in ("A", "B"):
            got = _snapshot(*box[tag])
            assert got["lead_status"] == expected[tag]["lead_status"]
            assert got == expected[tag]
    finally:
        gate["on"] = False
        for event in arrived.values():
            event.set()
        _join(threads)
        runtime.reset_delineator_cache()


def test_concurrent_first_get_delineator_builds_one_openecg(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two first calls build one OpenEcg instance and load the model once.

    Both threads pass ``resolve_delineator`` before either constructs. The first
    constructor then waits inside the cache section. A second entry there means
    the check-then-set ran twice.
    """
    runtime.reset_delineator_cache()
    real_resolve = runtime.resolve_delineator
    real_instantiate = runtime._instantiate
    resolved: list[int] = []
    entries: list[int] = []
    created: list[Any] = []
    loads: list[int] = []
    both_resolved = threading.Event()
    second_entered = threading.Event()
    release = threading.Event()
    probe = threading.Lock()
    threads: list[threading.Thread] = []

    def counting_resolve(name):
        result = real_resolve(name)
        with probe:
            resolved.append(threading.get_ident())
            if len(resolved) >= 2:
                both_resolved.set()
        if not both_resolved.wait(_JOIN_S):
            raise RuntimeError("second get_delineator did not finish resolve_delineator")
        return result

    def counting_instantiate(name):
        with probe:
            entries.append(threading.get_ident())
            first = len(entries) == 1
        if first:
            if not release.wait(_JOIN_S):
                raise RuntimeError("first OpenEcg constructor was not released")
        else:
            second_entered.set()
        obj = real_instantiate(name)
        with probe:
            created.append(obj)
        return obj

    def counting_load():
        with probe:
            loads.append(threading.get_ident())
        return object()

    monkeypatch.setattr(runtime, "resolve_delineator", counting_resolve)
    monkeypatch.setattr(runtime, "_instantiate", counting_instantiate)
    monkeypatch.setattr(openecg_module, "load_openecg_model", counting_load)
    results: list[tuple[Any, str]] = []
    errors: list[tuple[str, BaseException]] = []

    def run(tag: str) -> None:
        try:
            results.append(runtime.get_delineator("OpenEcg"))
        except BaseException as exc:
            errors.append((tag, exc))

    try:
        threads = [
            threading.Thread(target=run, args=(tag,), name=f"load-{tag}")
            for tag in ("A", "B")
        ]
        for thread in threads:
            thread.start()
        assert both_resolved.wait(_JOIN_S), "both threads did not reach the cache section"
        # An unlocked check lets the second thread into _instantiate while the
        # first is held there. The locked check does not.
        second_entered.wait(_RACE_WINDOW_S)
        release.set()
        _join(threads)
        assert not errors, _errors(errors)
        assert len(results) == 2
        assert len(created) == 1
        assert len(loads) == 1
        assert results[0][1] == "OpenEcg"
        assert results[1][1] == "OpenEcg"
        assert results[0][0] is results[1][0]
        assert results[0][0] is created[0]
        assert isinstance(results[0][0], openecg_module.OpenEcgDelineator)
    finally:
        release.set()
        _join(threads)
        runtime.reset_delineator_cache()
