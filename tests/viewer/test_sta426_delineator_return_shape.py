"""STA-426: every selectable delineator returns exactly three items from get_ecg_parameters."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import numpy as np
import pytest

from delineation.delineation_models import OpenEcg as openecg_module
from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator
from delineation.delineation_models.neurokit_base import NeuroKitDelineator
from delineation.delineation_models.NeurokitDwt import NeuroKitDwtDelineator
from delineation.delineation_models.NeurokitProminence import NeuroKitProminenceDelineator
from delineation.signal_utils import load_npy_with_metadata
from ecgpipeline.paths import UPLOADED_LABEL_FILENAME, UPLOADED_SIGNAL_FILENAME
from symptom_detection.delineation_runtime import _instantiate, list_available_strategy_names
from symptom_detection.evaluate_recording import signal_from_arrays
from tests.dataset_paths import committed_record_dir, missing_record_reason, record_signal_id


def _small_signal() -> dict[str, Any]:
    return {"sampling_rate": 500, "channels": {"II": np.zeros(1000, dtype=float)}}


def _stub_neurokit_dwt(delineator: NeuroKitDwtDelineator) -> None:
    delineator._get_r_peaks = lambda signal, leads=None: {
        "II": {"R_peaks": np.array([100], dtype=int)}
    }
    delineator._clean_signal = lambda signal: signal

    def fake_delineate(_lead_signal, _sampling_rate, _r_peaks, method: str, **_kwargs):
        if method == "peaks":
            return {
                "ECG_P_Peaks": np.array([50.0]),
                "ECG_Q_Peaks": np.array([95.0]),
                "ECG_S_Peaks": np.array([105.0]),
                "ECG_T_Peaks": np.array([200.0]),
            }
        if method == "dwt":
            return {
                "ECG_P_Onsets": np.array([40.0]),
                "ECG_P_Peaks": np.array([50.0]),
                "ECG_P_Offsets": np.array([60.0]),
                "ECG_R_Onsets": np.array([90.0]),
                "ECG_R_Offsets": np.array([110.0]),
                "ECG_T_Onsets": np.array([180.0]),
                "ECG_T_Peaks": np.array([200.0]),
                "ECG_T_Offsets": np.array([220.0]),
            }
        raise AssertionError(f"unexpected method {method!r}")

    delineator._safe_ecg_delineate = fake_delineate


def _stub_neurokit_prominence(delineator: NeuroKitProminenceDelineator) -> None:
    delineator._get_r_peaks = lambda signal, leads=None: {
        "II": {"R_peaks": np.array([100], dtype=int)}
    }
    delineator._clean_signal = lambda signal: signal

    def fake_delineate(_lead_signal, _sampling_rate, _r_peaks, method: str, **_kwargs):
        if method != "prominence":
            raise AssertionError(f"unexpected method {method!r}")
        return {
            "ECG_P_Onsets": np.array([40.0]),
            "ECG_P_Peaks": np.array([50.0]),
            "ECG_P_Offsets": np.array([60.0]),
            "ECG_Q_Peaks": np.array([95.0]),
            "ECG_S_Peaks": np.array([105.0]),
            "ECG_R_Onsets": np.array([90.0]),
            "ECG_R_Offsets": np.array([110.0]),
            "ECG_T_Onsets": np.array([180.0]),
            "ECG_T_Peaks": np.array([200.0]),
            "ECG_T_Offsets": np.array([220.0]),
        }

    delineator._safe_ecg_delineate = fake_delineate


def _ludb_record_1_signal() -> dict[str, Any] | None:
    folder = committed_record_dir("ludb", "1")
    if folder is None:
        return None
    npy = folder / UPLOADED_SIGNAL_FILENAME
    matrix, sampling_rate, names = load_npy_with_metadata(npy)
    json.loads((folder / UPLOADED_LABEL_FILENAME).read_text(encoding="utf-8"))
    return signal_from_arrays(
        matrix,
        sampling_rate,
        names,
        metadata={
            "dataset": "ludb",
            "record_id": "1",
            "signal_id": record_signal_id(folder, "ludb", "1"),
            "window_start_sample": 0,
            "source_path": str(npy),
        },
    )


def test_delineate_rejects_two_item_get_ecg_parameters() -> None:
    """AC2: neurokit_base must not tolerate a 2-item get_ecg_parameters return."""
    delineator = NeuroKitDelineator()
    signal = _small_signal()
    delineator.get_ecg_parameters = lambda _signal: (_signal, {})
    with pytest.raises(IndexError):
        delineator.delineate(signal)


@pytest.mark.parametrize("strategy_name", list_available_strategy_names())
def test_selectable_delineator_get_ecg_parameters_returns_three_items(
    strategy_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC1/AC2: callers always see (clean signal, features, third slot)."""
    signal = _small_signal()
    delineator = _instantiate(strategy_name)
    if strategy_name == "GroundTruthLudb":
        ludb = _ludb_record_1_signal()
        if ludb is None:
            pytest.skip(missing_record_reason("ludb", "1"))
        signal = ludb
        assert isinstance(delineator, GroundTruthLudbDelineator)
    elif strategy_name == "NeurokitDwt":
        assert isinstance(delineator, NeuroKitDwtDelineator)
        _stub_neurokit_dwt(delineator)
    elif strategy_name == "NeurokitProminence":
        assert isinstance(delineator, NeuroKitProminenceDelineator)
        _stub_neurokit_prominence(delineator)
    elif strategy_name == "OpenEcg":
        monkeypatch.setattr(openecg_module, "load_openecg_model", lambda: object())

        def stub_infer(series, fs, model=None):
            del fs, model
            return np.zeros(int(np.asarray(series).size), dtype=np.int16)

        monkeypatch.setattr(openecg_module, "infer_lead_frame", stub_infer)

    result = delineator.get_ecg_parameters(signal)
    assert isinstance(result, tuple)
    assert len(result) == 3, (
        f"{strategy_name}.get_ecg_parameters returned {len(result)} items; expected 3"
    )


@pytest.mark.skipif(not openecg_module.openecg_imports_ok(), reason="OpenECG runtime missing")
def test_concurrent_load_openecg_model_builds_one_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC4: real load_openecg_model under _MODEL_LOCK builds exactly one session."""
    openecg_module.reset_openecg_model()
    real_build = openecg_module.build_openecg_session
    build_calls: list[int] = []
    probe = threading.Lock()
    release = threading.Event()
    threads: list[threading.Thread] = []

    def counting_build(model_bytes: bytes) -> Any:
        with probe:
            build_calls.append(threading.get_ident())
            first = len(build_calls) == 1
        if first:
            time.sleep(0.05)
            if not release.wait(15.0):
                raise RuntimeError("first build_openecg_session was not released")
        return real_build(model_bytes)

    monkeypatch.setattr(openecg_module, "build_openecg_session", counting_build)
    loaded: list[Any] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            loaded.append(openecg_module.load_openecg_model())
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=run, name=f"load-{i}") for i in range(6)]
        for thread in threads:
            thread.start()
        release.wait(1.0)
        release.set()
        for thread in threads:
            thread.join(timeout=15.0)
        assert not errors, errors
        assert len(loaded) == len(threads)
        assert len(build_calls) == 1
        assert loaded[0] is not None
        assert all(item is loaded[0] for item in loaded)
    finally:
        release.set()
        for thread in threads:
            thread.join(timeout=1.0)
        openecg_module.reset_openecg_model()