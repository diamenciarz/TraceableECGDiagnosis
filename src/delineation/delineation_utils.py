from typing import TypedDict, Dict, List, Tuple, Any, Mapping, NotRequired, Sequence
import numpy as np
from ecgpipeline.content_hash import BEAT_POLICY, NO_QRS_STATUS
from symptom_detection.beat_ir import (
    HeartbeatRecord,
    BeatBoundary,
    beats_from_aligned_features,
    is_finite_fiducial,
    qrs_anchored_spans,
)

# Delineator-declared STE baseline, kept as provenance. OpenEcg sets ``qrs_onset``
# on the cleaned signal. ST deviation does not branch on it: every delineator
# uses one baseline rule (STA-380), and a missing P never drops a beat.
BASELINE_FALLBACK_KEY = "baseline_fallback"
BASELINE_FALLBACK_QRS_ONSET = "qrs_onset"

# STA-291: Signal metadata key carrying the expert ``delineation`` block for one
# call. The block travels on the Signal, never on the shared delineator instance.
EXPERT_BLOCK_KEY = "expert_delineation_block"


class Signal(TypedDict):
    sampling_rate: int
    channels: dict[str, np.ndarray]
    metadata: NotRequired[dict[str, Any]]


def baseline_fallback_from_signal(signal: Signal | dict[str, Any] | None) -> str:
    """Return the delineator-declared STE baseline, or ``\"\"`` when unset."""
    if not isinstance(signal, dict):
        return ""
    metadata = signal.get("metadata") if isinstance(signal.get("metadata"), dict) else {}
    return str((metadata or {}).get(BASELINE_FALLBACK_KEY) or "").strip()


def baseline_fallback_from_heartbeats(beats: List[Any] | None) -> str:
    """STE baseline stamped on OpenEcg beats (app/rule path has no Signal metadata)."""
    for beat in beats or []:
        flag = str(getattr(beat, "baseline_fallback", "") or "").strip()
        if flag:
            return flag
    return ""

class IDelineator:
    """Abstract interface for any delineator.

    ``delineate`` returns one ``HeartbeatRecord`` per consensus QRS anchor.
    ``beat_id`` is the anchor index. ``anchor`` is the consensus R sample.
    A missing wave on a delineated lead is an absent key, not a guessed sample.
    A lead the delineator could not run is ``lead_status["failed"]`` on the
    cleaned signal, not a list of missing keys. No R peak on any lead stamps
    ``metadata["delineation_status"] == "no_qrs"`` and returns zero beats.
    The beat span is a nominal inclusive-end partition. A fiducial may sit
    outside that span and still belong to the beat.
    """

    def delineate(self, signal: Signal) -> Tuple[Signal, List[HeartbeatRecord]]:
        """
        Delineate the ECG signal.
        
        Returns
        -------
        - clean_signal : Signal
            The cleaned ECG signal, with ``beat_policy``, ``produced_fiducials``
            and ``lead_status`` on ``metadata``. ``delineation_status`` is
            ``no_qrs`` when there is no consensus anchor.
        - heartbeat_ECG_features : List[HeartbeatRecord]
            One record per consensus anchor, or an empty list when the status
            is ``no_qrs``.
        """
        raise NotImplementedError
    
    def get_RR_intervals(self, ECG_features_per_heartbeat: List[HeartbeatRecord]) -> np.ndarray:
        """
        Calculate the RR intervals from the R peaks in the ECG features.
        
        Returns
        -------
        - np.ndarray
            The RR intervals in samples.
        """
        raise NotImplementedError
    
    def get_ecg_parameters(self, signal: Signal) -> Tuple[Signal, Dict[str, Dict[str, np.ndarray]]]:
        """
        Get ECG parameters from the signal using NeuroKit2's delineation functions.
        
        Returns
        -------
        - clean_signal : Signal
            The cleaned ECG signal.
        - ECG_features : Dict[str, Dict[str, np.ndarray]]
            The extracted ECG features, including R peaks, PQRST peaks, and intervals.
        """
        raise NotImplementedError
    
    
def signal_to_dict(signal: np.ndarray, channel_names: list[str], sampling_rate=500) -> Signal:
    return {"sampling_rate": sampling_rate, "channels": {ch: signal[i, :] for i, ch in enumerate(channel_names)}}

def stamp_segmentation(
    signal: Signal,
    *,
    produced_fiducials: Sequence[str],
    lead_status: Mapping[str, str],
    anchors: Sequence[int],
    extras: Mapping[str, Mapping[str, int]] | None = None,
    no_qrs: bool | None = None,
) -> Signal:
    """Stamp the shared beat policy on the cleaned signal.

    ``no_qrs`` is the durable empty result when the caller searched and found
    no QRS. Pass ``no_qrs=False`` when every lead failed: that is a retryable
    miss, not a lasting empty record. Extras are written only when association
    left samples out.
    """
    from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS

    metadata = dict(signal.get("metadata") or {})
    metadata["beat_policy"] = BEAT_POLICY
    metadata["produced_fiducials"] = [str(key) for key in produced_fiducials]
    metadata["lead_status"] = {str(lead): str(status) for lead, status in lead_status.items()}
    durable_empty = (not anchors) if no_qrs is None else bool(no_qrs)
    if durable_empty:
        metadata["delineation_status"] = NO_QRS_STATUS
    elif not anchors:
        metadata["delineation_status"] = DELINEATION_MISSING_STATUS
    else:
        metadata.pop("delineation_status", None)
    if extras:
        metadata["fiducial_extras"] = {
            str(lead): {str(key): int(count) for key, count in dict(row).items()}
            for lead, row in extras.items()
            if row
        }
        if not metadata["fiducial_extras"]:
            metadata.pop("fiducial_extras", None)
    else:
        metadata.pop("fiducial_extras", None)
    signal["metadata"] = metadata
    return signal


def aligned_features_to_heartbeat_list(
    ECG_features: Dict[str, Dict[str, np.ndarray]],
    heartbeats: List[Tuple[int, int]],
    baseline_fallback: str = "",
    anchors: Sequence[int] | None = None,
) -> List[HeartbeatRecord]:
    """One ``HeartbeatRecord`` per consensus row.

    Fiducials are taken by index, not by time-binning. A missing wave is
    omitted on that lead (NaN) so neighbours keep the same ``beat_id``.
    ``anchors[i]`` is stored on beat ``i`` when the caller has the consensus
    list. The span end is the inclusive OpenECG end; it is not rewritten.
    """
    anchor_list = list(anchors) if anchors is not None else [None] * len(heartbeats)
    # beats_from_aligned_features requires int anchors. Fill only the provided ones.
    if anchors is None:
        records: List[HeartbeatRecord] = []
        flag = str(baseline_fallback or "")
        for index, (start, end) in enumerate(heartbeats):
            heartbeat = HeartbeatRecord(
                beat_id=index,
                boundary=BeatBoundary(int(start), int(end)),
                leads={},
                baseline_fallback=flag,
            )
            for lead, features in ECG_features.items():
                lead_peaks: Dict[str, int] = {}
                for feature_name, values in features.items():
                    arr = np.asarray(values, dtype=float).ravel()
                    if index >= arr.size:
                        continue
                    value = arr[index]
                    if is_finite_fiducial(value):
                        lead_peaks[feature_name] = int(round(float(value)))
                if lead_peaks:
                    heartbeat.leads[lead] = lead_peaks  # type: ignore[assignment]
            records.append(heartbeat)
        return records
    return beats_from_aligned_features(
        ECG_features,
        [(int(start), int(end)) for start, end in heartbeats],
        [int(anchor) for anchor in anchor_list],
        baseline_fallback=baseline_fallback,
    )

def get_features_from_heartbeats(ECG_features_per_heartbeat: list[HeartbeatRecord], leads_features: list[Tuple[str, str]]) -> Tuple[Dict[str, Dict[str, list]], list[int]]:
    """
    Keep heartbeats that have every requested (lead, feature) as a finite sample.

    A beat missing a P wave is dropped from P-dependent metrics (STE, PR, P
    amplitude) but still used by metrics that only need R/T. Beats whose
    requested fiducials are missing or NaN are skipped so downstream math
    never sees NaNs.

    Returns
    -------
    Tuple[Dict[str, Dict[str, list]], list[int]]
        Concatenated finite feature arrays of equal length, and the beat ids
        that produced them.
    """
    filtered_heartbeats = []
    heartbeat_indexes = []
    for heartbeat in ECG_features_per_heartbeat:
        if all(
            lead in heartbeat.leads
            and feature in heartbeat.leads[lead]
            and is_finite_fiducial(heartbeat.leads[lead][feature])
            for lead, feature in leads_features
        ):
            filtered_heartbeats.append(heartbeat)
            heartbeat_indexes.append(heartbeat.beat_id)

    ECG_features: Dict[str, Dict[str, list]] = {}
    for lead, feature in leads_features:
        if lead not in ECG_features:
            ECG_features[lead] = {}
        ECG_features[lead][feature] = [
            int(round(float(heartbeat.leads[lead][feature])))
            for heartbeat in filtered_heartbeats
        ]

    return ECG_features, heartbeat_indexes