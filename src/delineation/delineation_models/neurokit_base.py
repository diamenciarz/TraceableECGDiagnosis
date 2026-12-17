"""Shared NeuroKit delineation pipeline.

``NeuroKitDelineator`` is the base class for NeurokitDwt, NeurokitProminence,
and GroundTruthLudb. This module is not a selectable strategy: discovery only
lists PascalCase modules under ``delineation_models``.
"""

from contextvars import ContextVar
from delineation.delineation_utils import (
    Signal,
    IDelineator,
    aligned_features_to_heartbeat_list,
    stamp_segmentation,
)
from delineation.fiducial_order import apply_fiducial_order_check, format_violation_counts
from delineation.neurokit_ecg import ecg_clean, ecg_delineate, ecg_findpeaks
from symptom_detection.beat_ir import (
    HeartbeatRecord,
    beats_from_associated_features,
    consensus_anchors,
    features_are_index_aligned,
    qrs_anchored_spans,
)
from typing import List, Dict, Tuple, Any
import numpy as np

# Leads whose wave pass returned nothing, for the call now on this thread.
# Wave-method signatures stay fixed for the strategy overrides, so the set is
# not an instance attribute and not an extra argument.
_FAILED_LEADS: ContextVar[set[str] | None] = ContextVar("neurokit_failed_leads", default=None)


def _note_failed_lead(lead: str) -> None:
    failed = _FAILED_LEADS.get()
    if failed is not None:
        failed.add(str(lead))


class NeuroKitDelineator(IDelineator):
    """Shared clean / R-consensus / QRS-anchor pipeline. Not a selectable strategy.

    Concrete strategies override ``_get_pqst_peaks`` and
    ``_get_p_offsets_s_offsets_q_onsets_t_offsets``, or replace
    ``get_ecg_parameters``. The methods below are the inherited wave pass.
    A lead the wave pass could not run is recorded for that call only.
    """

    R_VOTE_LEAD_PRIORITY: List[str] = ["II", "V5", "V4", "V3", "V2", "I", "aVF"]
    # Keys this adapter asks NeuroKit to produce. GroundTruthLudb overrides it.
    PRODUCED_FIDUCIALS: Tuple[str, ...] = (
        "P_onsets",
        "P_peaks",
        "P_offsets",
        "Q_peaks",
        "R_onsets",
        "R_peaks",
        "R_offsets",
        "S_peaks",
        "T_onsets",
        "T_peaks",
        "T_offsets",
    )

    def __init__(self):
        self.R_SEARCH_RANGE: int = 20  # Search in +- 20 samples
        # NeuroKit ecg_segment needs enough R peaks to estimate HR; 1–2 peaks
        # yield NaN window lengths and ``int(nan)``.
        self.MIN_RPEAKS_FOR_DELINEATE: int = 3

    def _clean_signal(self, signal: Signal) -> Signal:
        signal["channels"] = {ch: ecg_clean(channel, sampling_rate=signal["sampling_rate"]) for ch, channel in signal["channels"].items()}  # type: ignore
        return signal
    
    def _clean_sorted(self, values: np.ndarray) -> list[int]:
        """Clean and sort a list of values, removing NaNs and converting to integers."""

        cleaned = []
        for v in values:
            if v == v:  # skip NaN
                cleaned.append(int(v))
        return sorted(cleaned)

    @staticmethod
    def _finite_r_peaks(values: Any) -> np.ndarray:
        arr = np.asarray(values, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return np.array([], dtype=int)
        return np.round(arr).astype(int)

    def _safe_ecg_delineate(self, lead_signal, sampling_rate: int, r_peaks, method: str, **kwargs):
        """Call NeuroKit delineate; return None if HR/window math would crash."""
        peaks = self._finite_r_peaks(r_peaks)
        if peaks.size < self.MIN_RPEAKS_FOR_DELINEATE:
            return None
        try:
            _, waves = ecg_delineate(  # type: ignore[misc]
                lead_signal,
                sampling_rate=sampling_rate,
                rpeaks=peaks,
                method=method,
                **kwargs,
            )
            return waves
        except (ValueError, IndexError, FloatingPointError, KeyError):
            return None

    def _get_initial_r_peaks(self, cleaned_signal: Signal, leads:list[str]|None = None) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Get initial R peaks from cleaned signal using NeuroKit2's ecg_findpeaks function.
        
        Returns
        -------
        Dict[str, Dict[str, np.ndarray]]
            A dictionary where keys are lead names and values are dictionaries containing R peak indices.
        """
        if leads is None:
            leads = list(cleaned_signal["channels"].keys())
        
        sampling_rate = cleaned_signal["sampling_rate"]
        R_peaks: Dict[str, Dict[str, np.ndarray]] = {}
        for lead in leads:
            signal = cleaned_signal["channels"][lead]
            peaks = ecg_findpeaks(signal, sampling_rate=sampling_rate)
            R_peaks[lead] = {"R_peaks": self._finite_r_peaks(peaks["ECG_R_Peaks"])}
        return R_peaks

    def _select_vote_leads(self, ECG_features):
        return [ld for ld in self.R_VOTE_LEAD_PRIORITY if ld in ECG_features]
    
    def get_r_filtered_leads(self, ECG_features, vote_leads):
        """
        Get the target R peak count based on the majority vote across specified leads.
        Returns
        ------
        - List[str]
            A list of leads that have the target R peak count.
        """
        
        r_count_freq = {}
        lead_r_count = {}

        for ld in vote_leads:
            r_cnt = len(self._clean_sorted(ECG_features[ld].get("R_peaks", [])))
            lead_r_count[ld] = r_cnt
            r_count_freq[r_cnt] = r_count_freq.get(r_cnt, 0) + 1

        if not r_count_freq:
            return []
        target_r_count = max(r_count_freq, key=r_count_freq.get) # type: ignore
        r_filtered_leads = [ld for ld in vote_leads if lead_r_count[ld] == target_r_count]

        return r_filtered_leads

    def get_median_r_peaks(self, signal:Signal, ECG_features, r_filtered_leads):
        """
        Get the median R peaks across the specified leads.
        
        Returns
        ------
        - np.ndarray
            An array of median R peak indices.
        """
        if not r_filtered_leads:
            return ECG_features
        stacked = [self._finite_r_peaks(ECG_features[lead]["R_peaks"]) for lead in r_filtered_leads]
        lengths = {arr.size for arr in stacked}
        if len(lengths) != 1 or 0 in lengths:
            return ECG_features
        filtered_ECG_features = np.stack(stacked, axis=0)
        median_r_peaks = np.median(filtered_ECG_features, axis=0)
        median_r_peaks = median_r_peaks[np.isfinite(median_r_peaks)]
        if median_r_peaks.size == 0:
            return ECG_features
        median_r_peaks = np.round(median_r_peaks).astype(int)
        # For each value in each lead, check if the R_peak is within +- R_SEARCH_RANGE of each median R peak
        # If yes, keep that R value for the final delineation
        # If not, find the local argmax within the search range and use that as the R peak for that index
        corrected_ECG_features = {}
        for lead in ECG_features.keys():
            r_peaks = ECG_features[lead]["R_peaks"]
            corrected_r_peaks = []
            for median_r in median_r_peaks:
                # Find R peaks within the search range of the median R peak
                candidates = [r for r in r_peaks if abs(r - median_r) <= self.R_SEARCH_RANGE]
                if candidates:
                    # If there are candidates, choose the one closest to the median R peak
                    closest_r = min(candidates, key=lambda r: abs(r - median_r))
                    corrected_r_peaks.append(closest_r)
                else:
                    # If no candidates, find the local argmax within the search range
                    start = max(0, median_r - self.R_SEARCH_RANGE)
                    end = min(len(signal["channels"][lead]) - 1, median_r + self.R_SEARCH_RANGE)
                    local_segment = signal["channels"][lead][start:end + 1]
                    if len(local_segment) > 0:
                        local_argmax = np.argmax(local_segment) + start
                        corrected_r_peaks.append(local_argmax)
            corrected_ECG_features[lead] = ECG_features[lead].copy()
            corrected_ECG_features[lead]["R_peaks"] = np.array(corrected_r_peaks, dtype=int)
        return corrected_ECG_features

    def _get_r_peaks(self, cleaned_signal: Signal, leads:list[str]|None=None) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Get R peaks from cleaned signal using NeuroKit2's ecg_findpeaks function,
        with additional filtering and correction based on median R peaks across specified leads.
        """
        ECG_features = self._get_initial_r_peaks(cleaned_signal, leads)

        vote_leads = self._select_vote_leads(ECG_features)
        r_filtered_leads = self.get_r_filtered_leads(ECG_features, vote_leads)
        # Calculate median R peaks and correct R peaks in ECG_features based on the median
        ECG_features = self.get_median_r_peaks(cleaned_signal, ECG_features, r_filtered_leads)
        return ECG_features

    def _get_pqst_peaks(self, signal: Signal, ECG_features: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Dict[str, np.ndarray]]:
        sampling_rate = signal["sampling_rate"]
        for lead in signal["channels"].keys():
            lead_signal = signal["channels"][lead]
            r_peaks = ECG_features[lead]["R_peaks"]
            empty = np.array([], dtype=int)
            peaks = self._safe_ecg_delineate(lead_signal, sampling_rate, r_peaks, "peaks")
            if peaks is None:
                _note_failed_lead(lead)
                ECG_features[lead]["P_peaks"] = empty
                ECG_features[lead]["Q_peaks"] = empty
                ECG_features[lead]["S_peaks"] = empty
                ECG_features[lead]["T_peaks"] = empty
                continue
            ECG_features[lead]["P_peaks"] = np.array(peaks["ECG_P_Peaks"], dtype=float)
            ECG_features[lead]["Q_peaks"] = np.array(peaks["ECG_Q_Peaks"], dtype=float)
            ECG_features[lead]["S_peaks"] = np.array(peaks["ECG_S_Peaks"], dtype=float)
            ECG_features[lead]["T_peaks"] = np.array(peaks["ECG_T_Peaks"], dtype=float)
        return ECG_features
    
    def _get_p_offsets_s_offsets_q_onsets_t_offsets(self, signal: Signal, ECG_features: Dict[str, Dict[str, np.ndarray]]):
        sampling_rate = signal["sampling_rate"]
        for lead in signal["channels"].keys():
            lead_signal = signal["channels"][lead]
            r_peaks = ECG_features[lead]["R_peaks"]
            empty = np.array([], dtype=int)
            waves_dwt = self._safe_ecg_delineate(lead_signal, sampling_rate, r_peaks, "dwt")
            if waves_dwt is None:
                _note_failed_lead(lead)
                ECG_features[lead]["P_onsets"] = empty
                ECG_features[lead]["P_offsets"] = empty
                ECG_features[lead]["R_onsets"] = empty
                ECG_features[lead]["R_offsets"] = empty
                ECG_features[lead]["T_onsets"] = empty
                ECG_features[lead]["T_offsets"] = empty
                continue
            ECG_features[lead]["P_onsets"] = np.array(waves_dwt["ECG_P_Onsets"], dtype=float)
            ECG_features[lead]["P_offsets"] = np.array(waves_dwt["ECG_P_Offsets"], dtype=float)
            ECG_features[lead]["R_onsets"] = np.array(waves_dwt["ECG_R_Onsets"], dtype=float)
            ECG_features[lead]["R_offsets"] = np.array(waves_dwt["ECG_R_Offsets"], dtype=float)
            ECG_features[lead]["T_onsets"] = np.array(waves_dwt["ECG_T_Onsets"], dtype=float)
            ECG_features[lead]["T_offsets"] = np.array(waves_dwt["ECG_T_Offsets"], dtype=float)
        return ECG_features
    
    def get_RR_intervals(self, ECG_features_per_heartbeat: List[HeartbeatRecord]) -> np.ndarray:
        """RR intervals in samples. The arithmetic is ``rr_interval_samples``."""
        from symptom_detection.beat_ir import rr_interval_samples

        return np.asarray(rr_interval_samples(ECG_features_per_heartbeat), dtype=float)

    def get_ecg_parameters(
        self, signal: Signal
    ) -> Tuple[Signal, Dict[str, Dict[str, np.ndarray]], set[str]]:
        """
        Get ECG parameters from the signal using NeuroKit2's delineation functions.

        Returns
        -------
        - clean_signal : Signal
            The cleaned ECG signal.
        - ECG_features : Dict[str, Dict[str, np.ndarray]]
            The extracted ECG features, including R peaks, PQRST peaks, and intervals.
        - failed_leads : set[str]
            Leads whose wave pass returned nothing during this call.
        """
        failed: set[str] = set()
        token = _FAILED_LEADS.set(failed)
        try:
            clean_signal: Signal = self._clean_signal(signal)
            R_peaks = self._get_r_peaks(clean_signal)
            PQRST_peaks = self._get_pqst_peaks(clean_signal, R_peaks)
            ECG_features = self._get_p_offsets_s_offsets_q_onsets_t_offsets(clean_signal, PQRST_peaks)
            return clean_signal, ECG_features, set(failed)
        finally:
            _FAILED_LEADS.reset(token)

    def produced_fiducial_keys(self) -> Tuple[str, ...]:
        return tuple(self.PRODUCED_FIDUCIALS)

    def _signal_length(self, signal: Signal) -> int:
        lengths = [int(np.asarray(values).shape[0]) for values in signal["channels"].values()]
        return max(lengths) if lengths else 0

    def _lead_status_map(
        self,
        features: Dict[str, Dict[str, np.ndarray]],
        failed_leads: set[str],
    ) -> Dict[str, str]:
        failed = {str(lead) for lead in failed_leads}
        return {
            str(lead): "failed" if lead in failed else "delineated"
            for lead in features
        }

    def delineate(self, signal: Signal) -> Tuple[Signal, List[HeartbeatRecord]]:
        """One beat per consensus QRS anchor.

        Index-aligned adapters keep fiducial ``i`` on anchor ``i``, including a
        T offset that falls past the nominal cut. Independent lists (ground
        truth) use ``associate_to_anchors``. No anchor stamps ``no_qrs`` and
        returns zero beats.
        """
        fs = max(1, int(signal["sampling_rate"]))
        n_samples = self._signal_length(signal)
        print(
            f"[delineate] {0.0:.3f}–{n_samples / fs:.3f} s "
            f"({n_samples} samples @ {fs} Hz)",
            flush=True,
        )

        parameters = self.get_ecg_parameters(signal)
        clean_signal, ECG_features = parameters[0], parameters[1]
        failed_leads = set(parameters[2])
        vote = self._select_vote_leads(ECG_features) or list(ECG_features)
        anchors = consensus_anchors(ECG_features, vote)
        lead_status = self._lead_status_map(ECG_features, failed_leads)
        produced = self.produced_fiducial_keys()
        extras = None
        if not anchors:
            beats = []
        else:
            spans = qrs_anchored_spans(anchors, n_samples)
            # Ground truth always associates by position. An equal-length T list
            # is not index-aligned with the R list.
            if getattr(self, "ASSOCIATE_BY_POSITION", False) or not features_are_index_aligned(ECG_features, len(anchors)):
                beats, extras = beats_from_associated_features(ECG_features, spans, anchors)
            else:
                beats = aligned_features_to_heartbeat_list(ECG_features, spans, anchors=anchors)
        violation_counts = apply_fiducial_order_check(beats)
        metadata = dict(clean_signal.get("metadata") or {})
        metadata["fiducial_order_violations"] = dict(violation_counts)
        clean_signal["metadata"] = metadata
        every_lead_failed = bool(lead_status) and all(
            status == "failed" for status in lead_status.values()
        )
        stamp_segmentation(
            clean_signal,
            produced_fiducials=produced,
            lead_status=lead_status,
            anchors=anchors,
            extras=extras,
            no_qrs=(not anchors) and not every_lead_failed,
        )
        print(
            f"[delineate] heartbeats found: {len(beats)}",
            flush=True,
        )
        print(
            f"[delineate] fiducial-order violations: {format_violation_counts(violation_counts)}",
            flush=True,
        )
        return clean_signal, beats
