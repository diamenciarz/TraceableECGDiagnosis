"""STA-362: heartbeat boundaries when T–P pairs are missing."""

from __future__ import annotations

import json

import numpy as np
import pytest

from delineation.delineation_models.NeurokitDwt import NeuroKitDwtDelineator
from delineation.delineation_models.NeurokitProminence import NeuroKitProminenceDelineator
from delineation.delineation_models.neurokit_base import NeuroKitDelineator
from delineation.signal_utils import load_npy_with_metadata
from ecgpipeline.paths import UPLOADED_LABEL_FILENAME, UPLOADED_SIGNAL_FILENAME
from symptom_detection.evaluate_recording import signal_from_arrays
from tests.dataset_paths import committed_record_dir, missing_record_reason, record_signal_id


def _synthetic_no_tp_interval_features() -> dict:
    """Three R–R intervals with P and T marks outside every interval."""
    empty = np.array([], dtype=float)
    shared = {
        "P_onsets": np.array([50.0]),
        "P_peaks": np.array([70.0]),
        "P_offsets": np.array([90.0]),
        "Q_peaks": empty,
        "R_onsets": np.array([380.0, 880.0, 1380.0]),
        "R_peaks": np.array([400, 900, 1400], dtype=int),
        "R_offsets": np.array([420.0, 920.0, 1420.0]),
        "S_peaks": empty,
        "T_onsets": np.array([1750.0]),
        "T_peaks": np.array([1770.0]),
        "T_offsets": np.array([1800.0]),
    }
    return {"II": dict(shared), "V5": dict(shared)}


def test_delineate_synthetic_signal_with_no_tp_pairs(capsys):
    """STA-362's IndexError path now yields one beat per R, not one merged beat."""
    signal = {"sampling_rate": 500, "channels": {"II": np.zeros(2000), "V5": np.zeros(2000)}}
    features = _synthetic_no_tp_interval_features()
    delineator = NeuroKitDelineator()
    delineator.get_ecg_parameters = lambda _signal: (signal, features, set())

    cleaned, beats = delineator.delineate(signal)

    assert len(beats) == 3
    assert [beat.anchor for beat in beats] == [400, 900, 1400]
    assert cleaned["metadata"]["fiducial_order_violations"] is not None
    out = capsys.readouterr().out
    assert "heartbeats found: 3" in out


def _load_ludb_45():
    folder = committed_record_dir("ludb", "45")
    if folder is None:
        pytest.skip(missing_record_reason("ludb", "45"))
    npy = folder / UPLOADED_SIGNAL_FILENAME
    label_path = folder / UPLOADED_LABEL_FILENAME
    matrix, sampling_rate, names = load_npy_with_metadata(npy)
    label = json.loads(label_path.read_text(encoding="utf-8"))
    signal = signal_from_arrays(
        matrix,
        sampling_rate,
        names,
        metadata={
            "dataset": "ludb",
            "record_id": "45",
            "signal_id": record_signal_id(folder, "ludb", "45"),
            "window_start_sample": 0,
            "source_path": str(npy),
        },
    )
    return signal, label


@pytest.mark.parametrize(
    "delineator_cls",
    [NeuroKitDwtDelineator, NeuroKitProminenceDelineator],
)
def test_ludb_45_delineation_does_not_raise(delineator_cls):
    signal, _label = _load_ludb_45()
    cleaned, beats = delineator_cls().delineate(signal)
    assert beats
    assert cleaned["sampling_rate"] == signal["sampling_rate"]
