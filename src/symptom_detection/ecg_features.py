import re
from typing import Callable, Dict, List, Any
from delineation.delineation_utils import (
    Signal,
    get_features_from_heartbeats,
)
from symptom_detection.beat_ir import HeartbeatRecord, consecutive_r_peak_pairs, rr_interval_samples
import numpy as np

# Builtin metric units from the metric definitions and GraphBuilder descriptions
# (STA-355: intervals and QTc are milliseconds; ST is millimetres via MM_PER_MV).
METRIC_UNITS: Dict[str, str] = {
    "heart_rate": "bpm",
    "hr_min": "bpm",
    "hr_max": "bpm",
    "pr_interval": "ms",
    "rr_interval": "ms",
    "qrs_duration": "ms",
    "qt_interval": "ms",
    "jt_interval": "ms",
    "qtc_bazett": "ms",
    "qtc_fridericia": "ms",
    "p_amplitude": "mV",
    "r_amplitude": "mV",
    "s_amplitude": "mV",
    "t_amplitude": "mV",
    "st_deviation_j_point": "mm",
    "st_deviation_60ms": "mm",
    "st_deviation_80ms": "mm",
}

# Longest first so ``_III`` is not eaten as ``_I``.
_LEAD_SUFFIXES = ("aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6", "III", "II", "I")
_LEAD_IN_FEATURE = re.compile(r"_lead_[A-Za-z][A-Za-z0-9]*$", re.I)


def _metric_key(feature_id: str) -> str:
    text = str(feature_id or "").strip()
    if not text:
        return ""
    match = _LEAD_IN_FEATURE.search(text)
    if match:
        text = text[: match.start()]
    else:
        for lead in _LEAD_SUFFIXES:
            suffix = f"_{lead}"
            if text.endswith(suffix) or text.endswith(suffix.lower()):
                text = text[: -len(suffix)]
                break
    return text.lower()


def unit_for_feature(feature_id: str) -> str:
    """Unit from the builtin metric definitions. Empty when the stem is unknown."""
    return METRIC_UNITS.get(_metric_key(feature_id), "")


def _rr_interval_samples(heartbeat_ECG_features: List[HeartbeatRecord]) -> np.ndarray:
    """Finite RR lengths in samples, or empty when no consecutive R pairs exist."""
    return np.asarray(rr_interval_samples(heartbeat_ECG_features), dtype=float)


def _rr_mean_samples(heartbeat_ECG_features: List[HeartbeatRecord]) -> float | None:
    rr = _rr_interval_samples(heartbeat_ECG_features)
    if rr.size == 0:
        return None
    return float(rr.mean())

def metric_heart_rate(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """Heart Rate - Beats per Minute"""
    RR_mean = _rr_mean_samples(heartbeat_ECG_features)
    if RR_mean is None:
        return None
    return 60.0 / (RR_mean / float(signal["sampling_rate"]))

def metric_hr_min(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """HR min - Minimum Heart Rate"""
    RR_intervals = _rr_interval_samples(heartbeat_ECG_features)
    if RR_intervals.size == 0:
        return None
    return 60.0 / (float(RR_intervals.max()) / float(signal["sampling_rate"]))

def metric_hr_max(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """HR max - Maximum Heart Rate"""
    RR_intervals = _rr_interval_samples(heartbeat_ECG_features)
    if RR_intervals.size == 0:
        return None
    return 60.0 / (float(RR_intervals.min()) / float(signal["sampling_rate"]))

def _interval(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str, start_feature:str, end_feature:str):
    leads_features = [(lead, start_feature), (lead, end_feature)]
    ECG_features, heartbeat_indexes = get_features_from_heartbeats(heartbeat_ECG_features, leads_features)
    start_values = ECG_features[lead][start_feature]
    end_values = ECG_features[lead][end_feature]

    values = (np.array(end_values) - np.array(start_values)) / float(signal["sampling_rate"]) * 1000.0
    intervals = [(start, end) for start, end in zip(start_values, end_values)]
    return values, intervals, leads_features, heartbeat_indexes

def metric_PR_interval(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """PR interval - PR Interval Duration in seconds"""
    return _interval(signal, heartbeat_ECG_features, lead, "P_onsets", "R_onsets")
    
def metric_RR_interval(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """RR interval - RR Interval Duration in seconds"""
    pairs = consecutive_r_peak_pairs(heartbeat_ECG_features, lead="II")
    if not pairs:
        return np.array([], dtype=float), [], [("II", "R_peaks")], []
    heartbeat_indexes = [beat_id for beat_id, _, _ in pairs]
    r_current = np.array([r0 for _, r0, _ in pairs], dtype=int)
    r_next = np.array([r1 for _, _, r1 in pairs], dtype=int)
    RR_intervals = (r_next - r_current).astype(float) / float(signal["sampling_rate"]) * 1000.0
    ranges = list(zip(r_current.tolist(), r_next.tolist()))
    return RR_intervals, ranges, [("II", "R_peaks")], heartbeat_indexes

def metric_QRS_duration(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """QRS duration - QRS Complex Duration in seconds"""
    return _interval(signal, heartbeat_ECG_features, lead, "R_onsets", "R_offsets")

def metric_QT_interval(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """QT interval - QT Interval Duration in seconds"""
    return _interval(signal, heartbeat_ECG_features, lead, "R_onsets", "T_offsets")

def metric_JT_interval(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """JT interval - JT Interval Duration in seconds"""
    return _interval(signal, heartbeat_ECG_features, lead, "R_offsets", "T_offsets")

def metric_QTc_Bazett(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """
    QTc Bazett - Corrected QT Interval (in sec) using Bazett's formula
    Formula: QTc = QT / sqrt(RR)
    
    """
    leads_features = [(lead, "R_onsets"), (lead, "T_offsets")]
    ECG_features, heartbeat_indexes = get_features_from_heartbeats(heartbeat_ECG_features, leads_features)
    RR_mean = _rr_mean_samples(heartbeat_ECG_features)
    if RR_mean is None:
        return np.array([], dtype=float), np.empty((0, 2), dtype=int), leads_features, []
    R_onsets = np.array(ECG_features[lead]["R_onsets"], dtype=int)
    T_offsets = np.array(ECG_features[lead]["T_offsets"], dtype=int)
    fs = float(signal["sampling_rate"])
    RR_sec = RR_mean / fs
    QT_ms = (T_offsets - R_onsets) / fs * 1000.0
    QTc_Bazett = QT_ms / (RR_sec ** 0.5)
    # Indexes are where QT was measured: [R_onsets, T_offsets] per beat. A duration is never a position.
    return QTc_Bazett, np.column_stack([R_onsets, T_offsets]), leads_features, heartbeat_indexes
    

def metric_QTc_Fridericia(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """
    QTc Fridericia - Corrected QT Interval (in sec) using Fridericia's formula
    Formula: QTc = QT / (RR ** (1/3))
    """
    leads_features = [(lead, "R_onsets"), (lead, "T_offsets")]
    ECG_features, heartbeat_indexes = get_features_from_heartbeats(heartbeat_ECG_features, leads_features)
    RR_mean = _rr_mean_samples(heartbeat_ECG_features)
    if RR_mean is None:
        return np.array([], dtype=float), np.empty((0, 2), dtype=int), leads_features, []
    R_onsets = np.array(ECG_features[lead]["R_onsets"], dtype=int)
    T_offsets = np.array(ECG_features[lead]["T_offsets"], dtype=int)
    fs = float(signal["sampling_rate"])
    RR_sec = RR_mean / fs
    QT_ms = (T_offsets - R_onsets) / fs * 1000.0
    QTc_Fridericia = QT_ms / (RR_sec ** (1 / 3))
    return QTc_Fridericia, np.column_stack([R_onsets, T_offsets]), leads_features, heartbeat_indexes

def _as_sample_index_array(
    values: Any,
    channel_length: int,
    ids: list[int] | None = None,
) -> np.ndarray | tuple[np.ndarray, list[int]]:
    """Integer sample indexes in ``[0, channel_length)`` for ``channel[indexes]``."""
    arr = np.asarray(values)
    if arr.size == 0 or channel_length <= 0:
        empty = np.array([], dtype=int)
        return (empty, []) if ids is not None else empty
    indexes = np.asarray(arr, dtype=int).ravel()
    in_range = (indexes >= 0) & (indexes < int(channel_length))
    indexes = indexes[in_range]
    if ids is None:
        return indexes
    return indexes, np.asarray(ids)[in_range].tolist()


def _aligned_sample_index_arrays(
    channel_length: int,
    *index_lists: Any,
    ids: list[int] | None = None,
) -> tuple:
    """Integer, in-range sample indexes, with ``ids`` kept in the same rows."""
    empty_indexes = tuple(np.array([], dtype=int) for _ in index_lists)
    if not index_lists:
        return empty_indexes if ids is None else (*empty_indexes, [])
    arrays = [np.asarray(values, dtype=int).ravel() for values in index_lists]
    lengths = {arr.size for arr in arrays}
    if ids is not None:
        lengths.add(len(ids))
    if 0 in lengths or len(lengths) != 1:
        return empty_indexes if ids is None else (*empty_indexes, [])
    stacked = np.column_stack(arrays)
    if channel_length <= 0:
        return empty_indexes if ids is None else (*empty_indexes, [])
    in_range = np.all((stacked >= 0) & (stacked < int(channel_length)), axis=1)
    stacked = stacked[in_range]
    kept_ids = np.asarray(ids)[in_range].tolist() if ids is not None else None
    if stacked.size == 0:
        return empty_indexes if ids is None else (*empty_indexes, [])
    result = tuple(stacked[:, col] for col in range(stacked.shape[1]))
    if kept_ids is None:
        return result
    return (*result, kept_ids)


def _amplitude(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str, feature:str):
    leads_features = [(lead, feature)]
    ECG_features, heartbeat_indexes = get_features_from_heartbeats(heartbeat_ECG_features, leads_features)
    channel = signal["channels"][lead]
    indexes, heartbeat_indexes = _as_sample_index_array(
        ECG_features[lead][feature],
        len(channel),
        ids=heartbeat_indexes,
    )
    values = channel[indexes]
    return values, indexes, leads_features, heartbeat_indexes

def metric_P_amplitude(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """P amplitude - P Wave Amplitude"""
    return _amplitude(signal, heartbeat_ECG_features, lead, "P_peaks")

def metric_R_amplitude(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """R amplitude - R Wave Amplitude"""
    return _amplitude(signal, heartbeat_ECG_features, lead, "R_peaks")

def metric_S_amplitude(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """S amplitude - S Wave Amplitude"""
    return _amplitude(signal, heartbeat_ECG_features, lead, "S_peaks")

def metric_T_amplitude(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """T amplitude - T Wave Amplitude"""
    return _amplitude(signal, heartbeat_ECG_features, lead, "T_peaks")

# Standard ECG paper: 10 mm / mV. Builtin ST-deviation nodes are millimetres.
MM_PER_MV = 10.0


def _finite_channel_index(value: Any, channel_length: int) -> int | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    sample = int(round(number))
    if sample < 0 or sample >= int(channel_length):
        return None
    return sample


# STA-380: one ST baseline rule for every delineator.
ST_BASELINE_WINDOW_MS = 20
ST_BASELINE_MIN_MS = 10
ST_BASELINE_MAX_PTP_MV = 0.05
BASELINE_REF_PQ_WINDOW = "pq_window"
BASELINE_REF_QRS_ONSET = "qrs_onset_sample"
ST_OFFSET_MS: Dict[str, int] = {
    "st_deviation_j_point": 0,
    "st_deviation_60ms": 60,
    "st_deviation_80ms": 80,
}


def _ms_to_samples(ms: int, fs: float) -> int:
    """Rounded sample count for ``ms`` at ``fs``, never below 2."""
    return max(2, int((ms * fs + 500) // 1000))


def _j_plus_offset_sample(r_offset: Any, offset_samples: int, channel_length: int) -> int | None:
    """Sample index of J+offset, or None when it falls outside the signal.

    A J+offset past the end of the signal has no value to read. The beat is
    dropped from the metric, like a beat with no QRS run, never read as 0.0.
    """
    base = _finite_channel_index(r_offset, channel_length)
    if base is None:
        return None
    return _finite_channel_index(base + int(offset_samples), channel_length)


def st_baseline(channel: np.ndarray, q: int, p: int | None, fs: float) -> tuple[float, str] | None:
    """Isoelectric reference for one beat, and which rule produced it.

    ``q`` is the QRS onset sample and ``p`` the P offset (None when missing).
    The reference is the mean of the ``ST_BASELINE_WINDOW_MS`` window just
    before ``q`` (``[q-w, q-1]``), clipped to start at ``p`` when ``p`` lies
    inside it. When the window cannot be used (``p`` at or after ``q``, a start
    before the record, fewer than ``ST_BASELINE_MIN_MS`` of samples, a
    non-finite sample, or a peak-to-peak above ``ST_BASELINE_MAX_PTP_MV``),
    the sample at ``q`` stands in. None means ``x[q]`` itself is not finite
    and the beat has no usable reference.
    """
    w = _ms_to_samples(ST_BASELINE_WINDOW_MS, fs)
    m = _ms_to_samples(ST_BASELINE_MIN_MS, fs)
    q_value = float(channel[q])
    if not np.isfinite(q_value):
        return None
    fallback = (q_value, BASELINE_REF_QRS_ONSET)
    if p is not None and p >= q:
        return fallback
    start = q - w
    if p is not None and q - w <= p <= q - 1:
        start = p
    # Clip first, then test the start: the start is the clipped start.
    if start < 0 or q - start < m:
        return fallback
    window = np.asarray(channel[start:q], dtype=float)
    if window.size < m or not np.all(np.isfinite(window)):
        return fallback
    if float(np.max(window) - np.min(window)) > ST_BASELINE_MAX_PTP_MV:
        return fallback
    return float(np.mean(window)), BASELINE_REF_PQ_WINDOW


def _st_deviation_per_beat(
    signal: Signal,
    heartbeat_ECG_features: List[HeartbeatRecord],
    lead: str,
    offset_ms: int,
):
    """J (or J+delay) minus the beat's own isoelectric reference, in mm.

    One value per consensus beat on this lead, with the same rule for every
    delineator (``baseline_fallback`` is carried on beats but not read here).
    A beat is dropped when its QRS onset or J is missing, when J+offset lies
    outside the signal, or when the QRS-onset or J+offset sample is not
    finite. A missing P never drops a beat. Returns ``(values, j_indexes,
    leads_features, beat_ids, baseline_refs)``, all aligned row by row.
    """
    leads_features = [(lead, "P_offsets"), (lead, "R_onsets"), (lead, "R_offsets")]
    channel = np.asarray(signal["channels"][lead], dtype=float)
    n = int(channel.size)
    fs = float(signal["sampling_rate"])
    offset_samples = int(offset_ms * fs // 1000)
    values: list[float] = []
    j_indexes: list[int] = []
    beat_ids: list[int] = []
    refs: list[str] = []
    for beat in heartbeat_ECG_features:
        feats = beat.leads.get(lead) or {}
        q = _finite_channel_index(feats.get("R_onsets"), n)
        j = _j_plus_offset_sample(feats.get("R_offsets"), offset_samples, n)
        if q is None or j is None:
            continue
        j_value = float(channel[j])
        if not np.isfinite(j_value):
            continue
        p = _finite_channel_index(feats.get("P_offsets"), n)
        baseline = st_baseline(channel, q, p, fs)
        if baseline is None:
            continue
        values.append((j_value - baseline[0]) * MM_PER_MV)
        j_indexes.append(j)
        beat_ids.append(int(beat.beat_id))
        refs.append(baseline[1])
    return (
        np.asarray(values, dtype=float),
        np.asarray(j_indexes, dtype=int),
        leads_features,
        beat_ids,
        refs,
    )


def _st_deviation_with_delay(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead: str, offset_ms: int):
    """Public 4-tuple view of the shared ST loop (values, J indexes, features, beat ids)."""
    return _st_deviation_per_beat(signal, heartbeat_ECG_features, lead, offset_ms)[:4]

def metric_ST_deviation_J_point(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """ST-deviation at the J-point (mm). Signed; not age- or sex-adjusted ST elevation."""
    return _st_deviation_with_delay(signal, heartbeat_ECG_features, lead, offset_ms=0)

def metric_ST_deviation_60ms(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """ST-deviation 60 ms after the J-point (mm). Signed; not age- or sex-adjusted ST elevation."""
    return _st_deviation_with_delay(signal, heartbeat_ECG_features, lead, offset_ms=60)

def metric_ST_deviation_80ms(signal: Signal, heartbeat_ECG_features: List[HeartbeatRecord], lead:str):
    """ST-deviation 80 ms after the J-point (mm). Signed; not age- or sex-adjusted ST elevation."""
    return _st_deviation_with_delay(signal, heartbeat_ECG_features, lead, offset_ms=80)

NUMERICAL_METRICS: Dict[str, Callable] = {
    "heart_rate": metric_heart_rate,
    "hr_min": metric_hr_min,
    "hr_max": metric_hr_max,
}
VECTOR_METRICS: Dict[str, Callable] = {
    "pr_interval": metric_PR_interval,
    "rr_interval": metric_RR_interval,
    "qrs_duration": metric_QRS_duration,
    "qt_interval": metric_QT_interval,
    "jt_interval": metric_JT_interval,
    "qtc_bazett": metric_QTc_Bazett,
    "qtc_fridericia": metric_QTc_Fridericia,
    "p_amplitude": metric_P_amplitude,
    "r_amplitude": metric_R_amplitude,
    "s_amplitude": metric_S_amplitude,
    "t_amplitude": metric_T_amplitude,
    "st_deviation_j_point": metric_ST_deviation_J_point,
    "st_deviation_60ms": metric_ST_deviation_60ms,
    "st_deviation_80ms": metric_ST_deviation_80ms,
}

_BUILTIN_VECTOR_METRICS: Dict[str, Callable] = dict(VECTOR_METRICS)


def compute_ecg_metrics(
    signal: Signal,
    heartbeat_ECG_features: List[HeartbeatRecord],
    requested_metrics: List[tuple[str, str]],
) -> Dict[tuple[str, str], Dict[str, Any]]:
    results = {}
    for lead, metric_name in requested_metrics:
        metric_key = str(metric_name).lower()
        if metric_key in NUMERICAL_METRICS:
            numerical_func = NUMERICAL_METRICS[metric_key]
            number = numerical_func(signal, heartbeat_ECG_features, lead)
            results[(lead, metric_name)] = {"number": number}
            # Value
        elif metric_key in VECTOR_METRICS:
            vector_func = VECTOR_METRICS[metric_key]
            st_offset = ST_OFFSET_MS.get(metric_key)
            if st_offset is not None and vector_func is _BUILTIN_VECTOR_METRICS.get(metric_key):
                values, intervals, leads_features, heartbeat_indexes, baseline_refs = _st_deviation_per_beat(
                    signal, heartbeat_ECG_features, lead, st_offset
                )
                results[(lead, metric_name)] = {
                    "values": values,
                    "intervals": intervals,
                    "leads_features": leads_features,
                    "heartbeat_indexes": heartbeat_indexes,
                    "baseline_refs": baseline_refs,
                }
                continue
            # Values, indexes, leads_features, heartbeat_indexes
            values, intervals, leads_features, heartbeat_indexes = vector_func(signal, heartbeat_ECG_features, lead)
            results[(lead, metric_name)] = {
                "values": values,
                "intervals": intervals,
                "leads_features": leads_features,
                "heartbeat_indexes": heartbeat_indexes,
            }
        else:
            raise ValueError(f"Unknown metric: {metric_name}")
    return results