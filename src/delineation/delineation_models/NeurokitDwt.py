from typing import Dict

import numpy as np

from delineation.delineation_models.neurokit_base import NeuroKitDelineator
from delineation.delineation_utils import Signal


class NeuroKitDwtDelineator(NeuroKitDelineator):
    """Shared NeuroKit pipeline with P and T peaks taken from DWT, not ``method="peaks"``."""

    def _get_pqst_peaks(
        self, signal: Signal, ECG_features: Dict[str, Dict[str, np.ndarray]]
    ) -> Dict[str, Dict[str, np.ndarray]]:
        sampling_rate = signal["sampling_rate"]
        for lead in signal["channels"].keys():
            lead_signal = signal["channels"][lead]
            r_peaks = ECG_features[lead]["R_peaks"]
            empty = np.array([], dtype=int)
            peaks = self._safe_ecg_delineate(lead_signal, sampling_rate, r_peaks, "peaks")
            ECG_features[lead]["P_peaks"] = empty
            ECG_features[lead]["T_peaks"] = empty
            if peaks is None:
                ECG_features[lead]["Q_peaks"] = empty
                ECG_features[lead]["S_peaks"] = empty
                continue
            ECG_features[lead]["Q_peaks"] = np.array(peaks["ECG_Q_Peaks"], dtype=float)
            ECG_features[lead]["S_peaks"] = np.array(peaks["ECG_S_Peaks"], dtype=float)
        return ECG_features

    def _get_p_offsets_s_offsets_q_onsets_t_offsets(
        self, signal: Signal, ECG_features: Dict[str, Dict[str, np.ndarray]]
    ):
        sampling_rate = signal["sampling_rate"]
        for lead in signal["channels"].keys():
            lead_signal = signal["channels"][lead]
            r_peaks = ECG_features[lead]["R_peaks"]
            empty = np.array([], dtype=int)
            waves_dwt = self._safe_ecg_delineate(lead_signal, sampling_rate, r_peaks, "dwt")
            if waves_dwt is None:
                ECG_features[lead]["P_onsets"] = empty
                ECG_features[lead]["P_offsets"] = empty
                ECG_features[lead]["P_peaks"] = empty
                ECG_features[lead]["R_onsets"] = empty
                ECG_features[lead]["R_offsets"] = empty
                ECG_features[lead]["T_onsets"] = empty
                ECG_features[lead]["T_offsets"] = empty
                ECG_features[lead]["T_peaks"] = empty
                continue
            ECG_features[lead]["P_onsets"] = np.array(waves_dwt["ECG_P_Onsets"], dtype=float)
            ECG_features[lead]["P_offsets"] = np.array(waves_dwt["ECG_P_Offsets"], dtype=float)
            ECG_features[lead]["P_peaks"] = np.array(waves_dwt["ECG_P_Peaks"], dtype=float)
            ECG_features[lead]["R_onsets"] = np.array(waves_dwt["ECG_R_Onsets"], dtype=float)
            ECG_features[lead]["R_offsets"] = np.array(waves_dwt["ECG_R_Offsets"], dtype=float)
            ECG_features[lead]["T_onsets"] = np.array(waves_dwt["ECG_T_Onsets"], dtype=float)
            ECG_features[lead]["T_offsets"] = np.array(waves_dwt["ECG_T_Offsets"], dtype=float)
            ECG_features[lead]["T_peaks"] = np.array(waves_dwt["ECG_T_Peaks"], dtype=float)
        return ECG_features
