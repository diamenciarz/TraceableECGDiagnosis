from typing import Dict

import numpy as np

from delineation.delineation_models.neurokit_base import NeuroKitDelineator
from delineation.delineation_utils import Signal

_WAVE_KEYS = {
    "P_onsets": "ECG_P_Onsets",
    "P_peaks": "ECG_P_Peaks",
    "P_offsets": "ECG_P_Offsets",
    "Q_peaks": "ECG_Q_Peaks",
    "S_peaks": "ECG_S_Peaks",
    "R_onsets": "ECG_R_Onsets",
    "R_offsets": "ECG_R_Offsets",
    "T_onsets": "ECG_T_Onsets",
    "T_peaks": "ECG_T_Peaks",
    "T_offsets": "ECG_T_Offsets",
}


class NeuroKitProminenceDelineator(NeuroKitDelineator):
    """Shared NeuroKit pipeline with all ten fiducials from ``method="prominence"``."""

    PROMINENCE_WINDOWS: Dict[str, int] = {
        "max_qrs_interval": 180,
        "max_pr_interval": 300,
        "max_r_rise_time": 120,
        "typical_st_segment": 150,
        "max_p_basepoint_interval": 100,
        "max_r_basepoint_interval": 100,
        "max_t_basepoint_interval": 200,
    }

    def _get_pqst_peaks(
        self, signal: Signal, ECG_features: Dict[str, Dict[str, np.ndarray]]
    ) -> Dict[str, Dict[str, np.ndarray]]:
        sampling_rate = signal["sampling_rate"]
        for lead in signal["channels"].keys():
            lead_signal = signal["channels"][lead]
            r_peaks = ECG_features[lead]["R_peaks"]
            empty = np.array([], dtype=int)
            waves = self._safe_ecg_delineate(
                lead_signal,
                sampling_rate,
                r_peaks,
                "prominence",
                **self.PROMINENCE_WINDOWS,
            )
            if waves is None:
                for key in _WAVE_KEYS:
                    ECG_features[lead][key] = empty
                continue
            for key, nk_key in _WAVE_KEYS.items():
                ECG_features[lead][key] = np.array(waves[nk_key], dtype=float)
        return ECG_features

    def _get_p_offsets_s_offsets_q_onsets_t_offsets(
        self, signal: Signal, ECG_features: Dict[str, Dict[str, np.ndarray]]
    ):
        del signal
        return ECG_features
