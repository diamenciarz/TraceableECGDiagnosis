import numpy as np
import pytest

from delineation.delineation_models.NeurokitDwt import NeuroKitDwtDelineator
from symptom_detection.delineation_runtime import DEFAULT_DELINEATOR, get_delineator, list_available_strategy_names


def _fake_delineate(_lead_signal, _sampling_rate, _r_peaks, method: str):
    if method == "peaks":
        return {
            "ECG_P_Peaks": np.array([111.0]),
            "ECG_Q_Peaks": np.array([20.0]),
            "ECG_S_Peaks": np.array([30.0]),
            "ECG_T_Peaks": np.array([444.0]),
        }
    if method == "dwt":
        return {
            "ECG_P_Onsets": np.array([5.0]),
            "ECG_P_Peaks": np.array([10.0]),
            "ECG_P_Offsets": np.array([15.0]),
            "ECG_R_Onsets": np.array([90.0]),
            "ECG_R_Offsets": np.array([110.0]),
            "ECG_T_Onsets": np.array([200.0]),
            "ECG_T_Peaks": np.array([220.0]),
            "ECG_T_Offsets": np.array([240.0]),
        }
    raise AssertionError(f"unexpected method {method!r}")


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


def test_dwt_strategy_takes_p_and_t_peaks_from_dwt():
    delineator = NeuroKitDwtDelineator()
    methods = []

    def tracking_delineate(lead_signal, sampling_rate, r_peaks, method):
        methods.append(method)
        return _fake_delineate(lead_signal, sampling_rate, r_peaks, method)

    delineator._safe_ecg_delineate = tracking_delineate
    _stub_r_peaks(delineator)

    _, features, _failed = delineator.get_ecg_parameters(_lead_signal())
    lead = features["II"]
    assert lead["P_peaks"].tolist() == [10.0]
    assert lead["T_peaks"].tolist() == [220.0]
    assert lead["Q_peaks"].tolist() == [20.0]
    assert lead["S_peaks"].tolist() == [30.0]
    assert lead["P_onsets"].tolist() == [5.0]
    assert lead["T_offsets"].tolist() == [240.0]
    assert methods.count("peaks") == 1
    assert methods.count("dwt") == 1


def test_get_delineator_switches_to_dwt():
    names = list_available_strategy_names()
    assert names == ["GroundTruthLudb", "NeurokitDwt", "NeurokitProminence", "OpenEcg"]
    assert "neurokit_base" not in names
    assert "NeurokitConstrained" not in names
    assert DEFAULT_DELINEATOR == "OpenEcg"
    delineator, name = get_delineator("NeurokitDwt")
    assert name == "NeurokitDwt"
    assert delineator.__class__.__name__ == "NeuroKitDwtDelineator"
    default, default_name = get_delineator(None)
    assert default_name == "OpenEcg"
    assert default.__class__.__name__ == "OpenEcgDelineator"
    with pytest.raises(ValueError):
        get_delineator("neurokit")
    with pytest.raises(ValueError):
        get_delineator("NotARealStrategy")
    with pytest.raises(ValueError):
        get_delineator("neurokit_base")
