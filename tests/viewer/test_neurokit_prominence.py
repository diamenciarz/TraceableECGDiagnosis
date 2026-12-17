import numpy as np
import pytest

from delineation.delineation_models.NeurokitProminence import NeuroKitProminenceDelineator
from delineation.delineation_utils import signal_to_dict
from delineation.signal_utils import load_npy_with_metadata
from ecgpipeline.paths import UPLOADED_SIGNAL_FILENAME
from tests.dataset_paths import committed_record_dir, missing_record_reason
from symptom_detection.delineation_runtime import get_delineator, list_available_strategy_names

_TEN_KEYS = (
    "P_onsets",
    "P_peaks",
    "P_offsets",
    "Q_peaks",
    "S_peaks",
    "R_onsets",
    "R_offsets",
    "T_onsets",
    "T_peaks",
    "T_offsets",
)


def _fake_prominence(_lead_signal, _sampling_rate, _r_peaks, method: str, **_kwargs):
    if method != "prominence":
        raise AssertionError(f"unexpected method {method!r}")
    return {
        "ECG_P_Onsets": np.array([5.0]),
        "ECG_P_Peaks": np.array([10.0]),
        "ECG_P_Offsets": np.array([15.0]),
        "ECG_Q_Peaks": np.array([20.0]),
        "ECG_R_Onsets": np.array([90.0]),
        "ECG_R_Offsets": np.array([110.0]),
        "ECG_S_Peaks": np.array([30.0]),
        "ECG_T_Onsets": np.array([200.0]),
        "ECG_T_Peaks": np.array([220.0]),
        "ECG_T_Offsets": np.array([240.0]),
    }


def _lead_signal():
    return {
        "sampling_rate": 500,
        "channels": {"II": np.zeros(1000)},
    }


def _stub_r_peaks(delineator):
    delineator._get_r_peaks = lambda signal, leads=None: {
        "II": {"R_peaks": np.array([100, 200, 300], dtype=int)}
    }
    delineator._clean_signal = lambda signal: signal


def _finite_pairs(left, mid, right):
    left_arr = np.asarray(left, dtype=float)
    mid_arr = np.asarray(mid, dtype=float)
    right_arr = np.asarray(right, dtype=float)
    n = min(left_arr.size, mid_arr.size, right_arr.size)
    for i in range(n):
        a, b, c = left_arr[i], mid_arr[i], right_arr[i]
        if np.isfinite(a) and np.isfinite(b) and np.isfinite(c):
            yield float(a), float(b), float(c)


def test_prominence_strategy_uses_only_prominence_method():
    delineator = NeuroKitProminenceDelineator()
    methods = []

    def tracking_delineate(lead_signal, sampling_rate, r_peaks, method, **kwargs):
        methods.append(method)
        return _fake_prominence(lead_signal, sampling_rate, r_peaks, method, **kwargs)

    delineator._safe_ecg_delineate = tracking_delineate
    _stub_r_peaks(delineator)

    _, features, _failed = delineator.get_ecg_parameters(_lead_signal())
    lead = features["II"]
    assert lead["P_peaks"].tolist() == [10.0]
    assert lead["T_peaks"].tolist() == [220.0]
    assert lead["Q_peaks"].tolist() == [20.0]
    assert lead["S_peaks"].tolist() == [30.0]
    assert lead["P_onsets"].tolist() == [5.0]
    assert lead["R_onsets"].tolist() == [90.0]
    assert lead["T_offsets"].tolist() == [240.0]
    assert lead["R_peaks"].tolist() == [100, 200, 300]
    assert methods == ["prominence"]


def test_get_delineator_switches_to_prominence():
    names = list_available_strategy_names()
    assert "NeurokitProminence" in names
    delineator, name = get_delineator("NeurokitProminence")
    assert name == "NeurokitProminence"
    assert delineator.__class__.__name__ == "NeuroKitProminenceDelineator"


def test_prominence_delineator_on_sample_record():
    folder = committed_record_dir("ludb", "1")
    if folder is None:
        pytest.skip(missing_record_reason("ludb", "1"))
    matrix, sampling_rate, names = load_npy_with_metadata(folder / UPLOADED_SIGNAL_FILENAME)
    signal = signal_to_dict(matrix, names, sampling_rate=sampling_rate)
    delineator = NeuroKitProminenceDelineator()
    _, features, _failed = delineator.get_ecg_parameters(signal)
    assert "II" in features
    lead = features["II"]
    for key in _TEN_KEYS:
        assert key in lead, key
        values = np.asarray(lead[key], dtype=float)
        assert values.size > 0, key
        assert np.isfinite(values).any(), key
    assert "R_peaks" in lead
    assert np.asarray(lead["R_peaks"]).size > 0

    p_triples = list(_finite_pairs(lead["P_onsets"], lead["P_peaks"], lead["P_offsets"]))
    qrs_triples = list(_finite_pairs(lead["R_onsets"], lead["R_peaks"], lead["R_offsets"]))
    t_triples = list(_finite_pairs(lead["T_onsets"], lead["T_peaks"], lead["T_offsets"]))
    assert p_triples, "no finite P onset/peak/offset triple on lead II"
    assert qrs_triples, "no finite QRS onset/peak/offset triple on lead II"
    assert t_triples, "no finite T onset/peak/offset triple on lead II"
    for onset, peak, offset in p_triples:
        assert onset < peak < offset
    for onset, peak, offset in qrs_triples:
        assert onset < peak < offset
    for onset, peak, offset in t_triples:
        assert onset < peak < offset
