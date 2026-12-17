"""Default NeuroKit2 ECG clean / R-peak / PQRST helpers without the full package.

Copied from NeuroKit2 (BSD-3-Clause): default ``ecg_clean``, the neurokit
R-peak detector, and the ``peaks`` / ``dwt`` / ``prominence`` delineators.
Depends on numpy and scipy — not sklearn, pandas, matplotlib, pywt, or
``neurokit2`` itself. DWT uses NeuroKit2's quadratic-spline H/G convolution
banks, not ``pywt``. Prominence is Emrich et al. 2024 as in NeuroKit2's
``ecg_delineate.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.interpolate
import scipy.ndimage
import scipy.signal


def as_vector(signal: Any) -> np.ndarray:
    return np.asarray(signal, dtype=float).ravel()


def signal_zerocrossings(signal: Any, direction: str = "both") -> np.ndarray:
    df = np.diff(np.sign(as_vector(signal)))
    if direction in ["positive", "up"]:
        return np.where(df > 0)[0]
    if direction in ["negative", "down"]:
        return np.where(df < 0)[0]
    return np.nonzero(np.abs(df) > 0)[0]


def _signal_filter_sanitize(lowcut=None, highcut=None, sampling_rate=1000, normalize=False):
    if lowcut is not None and lowcut == 0:
        lowcut = None
    if highcut is not None and highcut == 0:
        highcut = None
    if lowcut is not None and highcut is not None:
        filter_type = "bandstop" if lowcut > highcut else "bandpass"
        freqs = list(np.sort([lowcut, highcut]))
    elif lowcut is not None:
        freqs = lowcut
        filter_type = "highpass"
    elif highcut is not None:
        freqs = highcut
        filter_type = "lowpass"
    else:
        raise ValueError("Need lowcut or highcut")
    if normalize is True:
        freqs = np.array(freqs) / (sampling_rate / 2)
    return freqs, filter_type


def _signal_filter_butterworth(signal, sampling_rate=1000, lowcut=None, highcut=None, order=5):
    freqs, filter_type = _signal_filter_sanitize(lowcut=lowcut, highcut=highcut, sampling_rate=sampling_rate)
    sos = scipy.signal.butter(order, freqs, btype=filter_type, output="sos", fs=sampling_rate)
    return scipy.signal.sosfiltfilt(sos, signal)


def _signal_filter_powerline(signal, sampling_rate, powerline=50):
    if sampling_rate >= 100:
        b = np.ones(int(sampling_rate / powerline))
    else:
        b = np.ones(2)
    a = [len(b)]
    return scipy.signal.filtfilt(b, a, signal, method="pad")


def signal_filter(
    signal,
    sampling_rate=1000,
    lowcut=None,
    highcut=None,
    method="butterworth",
    order=2,
    powerline=50,
    **_kwargs,
):
    method = str(method).lower()
    if method in {"powerline"}:
        return _signal_filter_powerline(signal, sampling_rate, powerline=powerline)
    return _signal_filter_butterworth(
        signal, sampling_rate=sampling_rate, lowcut=lowcut, highcut=highcut, order=order
    )


def _signal_smoothing(signal, kernel, size=5):
    window = scipy.signal.get_window(kernel, size)
    w = window / window.sum()
    x = np.concatenate((signal[0] * np.ones(size), signal, signal[-1] * np.ones(size)))
    smoothed = np.convolve(w, x, mode="same")
    return smoothed[size:-size]


def signal_smooth(signal, method="convolution", kernel="boxzen", size=10, alpha=0.1):
    del method, alpha
    signal = as_vector(signal)
    size = int(size)
    if size > len(signal) or size < 1:
        raise TypeError("signal_smooth(): 'size' should be between 1 and length of the signal.")
    if kernel == "boxcar":
        return scipy.ndimage.uniform_filter1d(signal, size, mode="nearest")
    if kernel == "boxzen":
        x = scipy.ndimage.uniform_filter1d(signal, size, mode="nearest")
        return _signal_smoothing(x, kernel="parzen", size=size)
    return _signal_smoothing(signal, kernel=kernel, size=size)


def signal_resample(signal, desired_length=(), sampling_rate=None, desired_sampling_rate=None, method="interpolation"):
    signal = as_vector(signal)
    if desired_length == ():
        desired_length = int(np.round(len(signal) * desired_sampling_rate / sampling_rate))
    if len(signal) == desired_length:
        return signal
    method = str(method).lower()
    if method == "numpy":
        return np.interp(
            np.linspace(0.0, 1.0, desired_length, endpoint=False),
            np.linspace(0.0, 1.0, len(signal), endpoint=False),
            signal,
        )
    if method == "fft":
        return scipy.signal.resample(signal, desired_length)
    if method == "poly":
        return scipy.signal.resample_poly(signal, desired_length, len(signal))
    return scipy.ndimage.zoom(signal, desired_length / len(signal))


def _signal_rate(peaks, sampling_rate=1000, desired_length=None):
    peaks = np.asarray(peaks, dtype=float).ravel()
    if np.size(peaks) <= 3:
        n = int(desired_length) if desired_length is not None else len(peaks)
        return np.full(max(n, 0), np.nan)
    period = np.ediff1d(peaks, to_begin=0) / sampling_rate
    period[0] = np.mean(period[1:])
    if desired_length is None:
        return 60.0 / period
    x_new = np.arange(int(desired_length))
    interpolator = scipy.interpolate.PchipInterpolator(peaks, period, extrapolate=True)
    interpolated = interpolator(x_new)
    first_index = int(np.argmin(np.abs(x_new - peaks[0])))
    last_index = int(np.argmin(np.abs(x_new - peaks[-1])))
    interpolated[:first_index] = interpolated[first_index]
    interpolated[last_index + 1 :] = interpolated[last_index]
    return 60.0 / interpolated


def _signal_findpeaks_distances(peaks):
    if len(peaks) <= 2:
        return np.full(len(peaks), np.nan)
    distances_next = np.concatenate([[np.nan], np.abs(np.diff(peaks))])
    distances_prev = np.concatenate([distances_next[1:], [np.nan]])
    return np.array([np.nanmin(pair) for pair in zip(distances_next, distances_prev)])


def signal_findpeaks(signal, height_min=None, height_max=None):
    signal = as_vector(signal)
    peaks, _ = scipy.signal.find_peaks(signal)
    heights, _, __ = scipy.signal.peak_prominences(signal, peaks)
    widths, _, __, ___ = scipy.signal.peak_widths(signal, peaks, rel_height=0.5)
    info = {
        "Peaks": peaks,
        "Distance": _signal_findpeaks_distances(peaks),
        "Height": heights,
        "Width": widths,
    }
    if height_min is None and height_max is None:
        return info
    keep = np.full(len(info["Peaks"]), True)
    if height_max is not None:
        keep = np.logical_and(keep, info["Height"] <= height_max)
    if height_min is not None:
        keep = np.logical_and(keep, info["Height"] >= height_min)
    for key in list(info):
        info[key] = info[key][keep]
    return info


def ecg_clean(ecg_signal, sampling_rate=1000, method="neurokit", **kwargs):
    ecg_signal = as_vector(ecg_signal)
    n_missing = int(np.sum(np.isnan(ecg_signal)))
    if n_missing > 0:
        idx = np.arange(len(ecg_signal))
        good = np.isfinite(ecg_signal)
        ecg_signal = np.interp(idx, idx[good], ecg_signal[good])
    method = str(method).lower()
    if method not in {"nk", "nk2", "neurokit", "neurokit2"}:
        raise ValueError("ecg_clean(): only method='neurokit' is implemented locally")
    clean = signal_filter(
        signal=ecg_signal,
        sampling_rate=sampling_rate,
        lowcut=0.5,
        method="butterworth",
        order=5,
    )
    return signal_filter(signal=clean, sampling_rate=sampling_rate, method="powerline", **kwargs)


def _ecg_findpeaks_neurokit(
    signal,
    sampling_rate=1000,
    smoothwindow=0.1,
    avgwindow=0.75,
    gradthreshweight=1.5,
    minlenweight=0.4,
    mindelay=0.3,
    show=False,
):
    del show
    grad = np.gradient(signal)
    absgrad = np.abs(grad)
    smooth_kernel = int(np.rint(smoothwindow * sampling_rate))
    avg_kernel = int(np.rint(avgwindow * sampling_rate))
    smoothgrad = signal_smooth(absgrad, kernel="boxcar", size=smooth_kernel)
    avggrad = signal_smooth(smoothgrad, kernel="boxcar", size=avg_kernel)
    gradthreshold = gradthreshweight * avggrad
    mindelay = int(np.rint(sampling_rate * mindelay))
    qrs = smoothgrad > gradthreshold
    beg_qrs = np.where(np.logical_and(np.logical_not(qrs[0:-1]), qrs[1:]))[0]
    end_qrs = np.where(np.logical_and(qrs[0:-1], np.logical_not(qrs[1:])))[0]
    if len(beg_qrs) == 0:
        return np.array([])
    end_qrs = end_qrs[end_qrs > beg_qrs[0]]
    num_qrs = min(beg_qrs.size, end_qrs.size)
    min_len = np.mean(end_qrs[:num_qrs] - beg_qrs[:num_qrs]) * minlenweight
    peaks = [0]
    for i in range(num_qrs):
        beg = beg_qrs[i]
        end = end_qrs[i]
        if end - beg < min_len:
            continue
        data = signal[beg:end]
        locmax, props = scipy.signal.find_peaks(data, prominence=(None, None))
        if locmax.size > 0:
            peak = beg + locmax[np.argmax(props["prominences"])]
            if peak - peaks[-1] > mindelay:
                peaks.append(peak)
    peaks.pop(0)
    return np.asarray(peaks).astype(int)


def ecg_findpeaks(ecg_cleaned, sampling_rate=1000, method="neurokit", show=False, **kwargs):
    del show
    ecg_cleaned = as_vector(ecg_cleaned)
    method = str(method).lower()
    if method not in {"nk", "nk2", "neurokit", "neurokit2"}:
        raise ValueError("ecg_findpeaks(): only method='neurokit' is implemented locally")
    rpeaks = _ecg_findpeaks_neurokit(ecg_cleaned, sampling_rate=sampling_rate, **kwargs)
    return {"ECG_R_Peaks": rpeaks}


class _Col:
    def __init__(self, values: np.ndarray):
        self._values = np.asarray(values, dtype=float)

    @property
    def values(self) -> np.ndarray:
        return self._values

    def __array__(self, dtype=None):
        return np.asarray(self._values, dtype=dtype)

    def __len__(self) -> int:
        return int(self._values.size)

    def __neg__(self) -> "_Col":
        return _Col(-self._values)

    def __rmul__(self, other) -> "_Col":
        return _Col(other * self._values)

    def max(self):
        return float(np.nanmax(self._values)) if self._values.size else float("nan")

    def min(self):
        return float(np.nanmin(self._values)) if self._values.size else float("nan")


class _Index:
    def __init__(self, times: np.ndarray):
        self.values = np.asarray(times, dtype=float)

    def get_loc(self, key) -> int:
        matches = np.where(np.isclose(self.values, key))[0]
        if matches.size == 0:
            matches = np.where(self.values == key)[0]
        return int(matches[0])


class _Heartbeat:
    def __init__(self, values: np.ndarray, times: np.ndarray, index_samples: np.ndarray | None = None):
        self._values = np.asarray(values, dtype=float)
        self._times = np.asarray(times, dtype=float)
        self.index = _Index(self._times)
        if index_samples is None:
            self._index_samples = np.arange(len(self._values))
        else:
            self._index_samples = np.asarray(index_samples)

    def __getitem__(self, key):
        if key == "Signal":
            return _Col(self._values)
        if key == "Index":
            return self._index_samples
        raise KeyError(key)

    def _slice(self, mask: np.ndarray) -> "_Heartbeat":
        return _Heartbeat(self._values[mask], self._times[mask], self._index_samples[mask])

    def _slice_pos(self, slc: slice) -> "_Heartbeat":
        return _Heartbeat(self._values[slc], self._times[slc], self._index_samples[slc])

    @property
    def loc(self):
        return _Loc(self)

    @property
    def iloc(self):
        return _ILoc(self)


class _Loc:
    def __init__(self, heartbeat: _Heartbeat):
        self._heartbeat = heartbeat

    def __getitem__(self, key) -> _Heartbeat:
        times = self._heartbeat._times
        if isinstance(key, slice):
            start = times[0] if key.start is None else key.start
            stop = times[-1] if key.stop is None else key.stop
            mask = (times >= start) & (times <= stop)
            return self._heartbeat._slice(mask)
        raise TypeError(key)


class _ILoc:
    def __init__(self, heartbeat: _Heartbeat):
        self._heartbeat = heartbeat

    def __getitem__(self, key) -> _Heartbeat:
        if isinstance(key, slice):
            return self._heartbeat._slice_pos(key)
        raise TypeError(key)


def _ecg_segment_window(rpeaks, sampling_rate=1000, desired_length=(), ratio_pre=0.35):
    heart_rate = np.mean(_signal_rate(rpeaks, sampling_rate=sampling_rate, desired_length=desired_length))
    window_size = 60 / heart_rate
    epochs_start = ratio_pre * window_size
    epochs_end = (1 - ratio_pre) * window_size
    return -epochs_start, epochs_end, heart_rate


def ecg_segment(ecg_cleaned, rpeaks=None, sampling_rate=1000, show=False, **kwargs):
    del show, kwargs
    ecg_cleaned = as_vector(ecg_cleaned)
    rpeaks = np.asarray(rpeaks, dtype=float).ravel()
    if len(ecg_cleaned) < sampling_rate * 4:
        raise ValueError("The data length is too small to be segmented.")
    epochs_start, epochs_end, _hr = _ecg_segment_window(
        rpeaks=rpeaks, sampling_rate=sampling_rate, desired_length=len(ecg_cleaned)
    )
    epoch_max_duration = int(max((epochs_end - epochs_start) * sampling_rate, 1))
    buffer = epoch_max_duration
    padded = np.concatenate(
        [np.full(buffer, np.nan), ecg_cleaned, np.full(buffer, np.nan)]
    )
    heartbeats: dict[str, _Heartbeat] = {}
    for i, rpeak in enumerate(rpeaks):
        onset = int(rpeak) + buffer
        start = int(onset + (epochs_start * sampling_rate))
        end = int(onset + (epochs_end * sampling_rate))
        values = padded[start:end]
        times = np.linspace(start=epochs_start, stop=epochs_end, num=len(values), endpoint=True)
        index_samples = np.arange(start, end) - buffer
        heartbeats[str(i + 1)] = _Heartbeat(values, times, index_samples)
    return heartbeats


def _ecg_delineator_peak_Q(rpeak, heartbeat, R):
    segment = heartbeat.loc[:0]
    Q = signal_findpeaks(
        -1 * segment["Signal"],
        height_min=0.05 * (segment["Signal"].max() - segment["Signal"].min()),
    )
    if len(Q["Peaks"]) == 0:
        return np.nan, None
    Q = Q["Peaks"][-1]
    from_R = R - Q
    return rpeak - from_R, Q


def _ecg_delineator_peak_P(rpeak, heartbeat, R, Q):
    if Q is None:
        return np.nan, None
    segment = heartbeat.iloc[:Q]
    P = signal_findpeaks(
        segment["Signal"],
        height_min=0.05 * (segment["Signal"].max() - segment["Signal"].min()),
    )
    if len(P["Peaks"]) == 0:
        return np.nan, None
    P = P["Peaks"][np.argmax(P["Height"])]
    from_R = R - P
    return rpeak - from_R, P


def _ecg_delineator_peak_S(rpeak, heartbeat):
    segment = heartbeat.loc[0:]
    S = signal_findpeaks(
        -segment["Signal"],
        height_min=0.05 * (segment["Signal"].max() - segment["Signal"].min()),
    )
    if len(S["Peaks"]) == 0:
        return np.nan, None
    S = S["Peaks"][0]
    return rpeak + S, S


def _ecg_delineator_peak_T(rpeak, heartbeat, R, S):
    if S is None:
        return np.nan, None
    segment = heartbeat.iloc[R + S :]
    T = signal_findpeaks(
        segment["Signal"],
        height_min=0.05 * (segment["Signal"].max() - segment["Signal"].min()),
    )
    if len(T["Peaks"]) == 0:
        return np.nan, None
    T = S + T["Peaks"][np.argmax(T["Height"])]
    return rpeak + T, T


def _ecg_delineator_peak_P_onset(rpeak, heartbeat, R, P):
    if P is None:
        return np.nan
    segment = heartbeat.iloc[:P]
    try:
        signal = signal_smooth(segment["Signal"].values, size=R / 10)
    except TypeError:
        signal = as_vector(segment["Signal"])
    if len(signal) < 2:
        return np.nan
    signal = np.gradient(np.gradient(signal))
    P_onset = np.argmax(signal)
    from_R = R - P_onset
    return rpeak - from_R


def _ecg_delineator_peak_T_offset(rpeak, heartbeat, R, T):
    if T is None:
        return np.nan
    segment = heartbeat.iloc[R + T :]
    try:
        signal = signal_smooth(segment["Signal"].values, size=R / 10)
    except TypeError:
        signal = as_vector(segment["Signal"])
    if len(signal) < 2:
        return np.nan
    signal = np.gradient(np.gradient(signal))
    T_offset = np.argmax(signal)
    return rpeak + T + T_offset


def _ecg_delineator_peak(ecg, rpeaks=None, sampling_rate=1000):
    heartbeats = ecg_segment(ecg, rpeaks, sampling_rate)
    Q_list, P_list, S_list, T_list = [], [], [], []
    P_onsets, T_offsets = [], []
    for i, rpeak in enumerate(rpeaks):
        heartbeat = heartbeats[str(i + 1)]
        R = heartbeat.index.get_loc(np.min(heartbeat.index.values[heartbeat.index.values > 0]))
        Q_index, Q = _ecg_delineator_peak_Q(rpeak, heartbeat, R)
        Q_list.append(Q_index)
        P_index, P = _ecg_delineator_peak_P(rpeak, heartbeat, R, Q)
        P_list.append(P_index)
        S_index, S = _ecg_delineator_peak_S(rpeak, heartbeat)
        S_list.append(S_index)
        T_index, T = _ecg_delineator_peak_T(rpeak, heartbeat, R, S)
        T_list.append(T_index)
        P_onsets.append(_ecg_delineator_peak_P_onset(rpeak, heartbeat, R, P))
        T_offsets.append(_ecg_delineator_peak_T_offset(rpeak, heartbeat, R, T))
    return {
        "ECG_P_Peaks": P_list,
        "ECG_Q_Peaks": Q_list,
        "ECG_S_Peaks": S_list,
        "ECG_T_Peaks": T_list,
        "ECG_P_Onsets": P_onsets,
        "ECG_T_Offsets": T_offsets,
    }


def _dwt_resample_points(peaks, sampling_rate, desired_sampling_rate):
    if isinstance(peaks, np.ndarray):
        peaks = peaks.astype(dtype=np.int64)
    elif isinstance(peaks, list):
        peaks = np.array(peaks)
    peaks_resample = peaks * desired_sampling_rate / sampling_rate
    return [np.nan if np.isnan(x) else int(x) for x in peaks_resample.tolist()]


def _dwt_adjust_parameters(rpeaks, sampling_rate, duration=None, target=None):
    average_rate = np.median(_signal_rate(rpeaks, sampling_rate=sampling_rate))
    if target == "degree":
        scale_factor = (sampling_rate / 250) / (average_rate / 60)
        return int(np.log2(scale_factor))
    if target == "duration":
        return np.round(duration * (60 / average_rate), 3)
    raise ValueError(target)


def _dwt_compute_multiscales(ecg: np.ndarray, max_degree):
    def _apply_H_filter(signal_i, power=0):
        zeros = np.zeros(2**power - 1)
        timedelay = 2**power
        banks = np.r_[1.0 / 8, zeros, 3.0 / 8, zeros, 3.0 / 8, zeros, 1.0 / 8]
        signal_f = scipy.signal.convolve(signal_i, banks, mode="full")
        signal_f[:-timedelay] = signal_f[timedelay:]
        return signal_f

    def _apply_G_filter(signal_i, power=0):
        zeros = np.zeros(2**power - 1)
        timedelay = 2**power
        banks = np.r_[2, zeros, -2]
        signal_f = scipy.signal.convolve(signal_i, banks, mode="full")
        signal_f[:-timedelay] = signal_f[timedelay:]
        return signal_f

    dwtmatr = []
    intermediate_ret = np.array(ecg)
    for deg in range(max_degree):
        S_deg = _apply_G_filter(intermediate_ret, power=deg)
        T_deg = _apply_H_filter(intermediate_ret, power=deg)
        dwtmatr.append(S_deg)
        intermediate_ret = np.array(T_deg)
    dwtmatr = [arr[: len(ecg)] for arr in dwtmatr]
    return np.array(dwtmatr)


def _dwt_delineate_tp_peaks(
    ecg,
    rpeaks,
    dwtmatr,
    sampling_rate=250,
    qrs_width=0.13,
    p2r_duration=0.2,
    rt_duration=0.25,
    degree_tpeak=3,
    degree_ppeak=2,
    epsilon_T_weight=0.25,
    epsilon_P_weight=0.02,
):
    srch_bndry = int(0.5 * qrs_width * sampling_rate)
    degree_add = _dwt_adjust_parameters(rpeaks, sampling_rate, target="degree")
    p2r_duration = _dwt_adjust_parameters(rpeaks, sampling_rate, duration=p2r_duration, target="duration")
    rt_duration = _dwt_adjust_parameters(rpeaks, sampling_rate, duration=rt_duration, target="duration")
    tpeaks = []
    for rpeak_ in rpeaks:
        if np.isnan(rpeak_):
            tpeaks.append(np.nan)
            continue
        srch_idx_start = rpeak_ + srch_bndry
        srch_idx_end = rpeak_ + 2 * int(rt_duration * sampling_rate)
        dwt_local = dwtmatr[degree_tpeak + degree_add, srch_idx_start:srch_idx_end]
        if len(dwt_local) == 0:
            tpeaks.append(np.nan)
            continue
        height = epsilon_T_weight * np.sqrt(np.mean(np.square(dwt_local)))
        ecg_local = ecg[srch_idx_start:srch_idx_end]
        peaks, __ = scipy.signal.find_peaks(np.abs(dwt_local), height=height)
        peaks = list(filter(lambda p: np.abs(dwt_local[p]) > 0.025 * max(dwt_local), peaks))
        if dwt_local[0] > 0:
            peaks = [0] + peaks
        candidate_peaks = []
        candidate_peaks_scores = []
        for idx_peak, idx_peak_nxt in zip(peaks[:-1], peaks[1:]):
            correct_sign = dwt_local[idx_peak] > 0 and dwt_local[idx_peak_nxt] < 0
            if correct_sign:
                idx_zero = signal_zerocrossings(dwt_local[idx_peak : idx_peak_nxt + 1])[0] + idx_peak
                score = ecg_local[idx_zero] - (float(idx_zero) / sampling_rate - (rt_duration - 0.5 * qrs_width))
                candidate_peaks.append(idx_zero)
                candidate_peaks_scores.append(score)
        if not candidate_peaks:
            tpeaks.append(np.nan)
            continue
        tpeaks.append(candidate_peaks[np.argmax(candidate_peaks_scores)] + srch_idx_start)

    ppeaks = []
    for rpeak in rpeaks:
        if np.isnan(rpeak):
            ppeaks.append(np.nan)
            continue
        srch_idx_start = rpeak - 2 * int(p2r_duration * sampling_rate)
        srch_idx_end = rpeak - srch_bndry
        dwt_local = dwtmatr[degree_ppeak + degree_add, srch_idx_start:srch_idx_end]
        if len(dwt_local) == 0:
            ppeaks.append(np.nan)
            continue
        height = epsilon_P_weight * np.sqrt(np.mean(np.square(dwt_local)))
        ecg_local = ecg[srch_idx_start:srch_idx_end]
        peaks, __ = scipy.signal.find_peaks(np.abs(dwt_local), height=height)
        peaks = list(filter(lambda p: np.abs(dwt_local[p]) > 0.025 * max(dwt_local), peaks))
        if dwt_local[0] > 0:
            peaks = [0] + peaks
        candidate_peaks = []
        candidate_peaks_scores = []
        for idx_peak, idx_peak_nxt in zip(peaks[:-1], peaks[1:]):
            correct_sign = dwt_local[idx_peak] > 0 and dwt_local[idx_peak_nxt] < 0
            if correct_sign:
                idx_zero = signal_zerocrossings(dwt_local[idx_peak : idx_peak_nxt + 1])[0] + idx_peak
                score = ecg_local[idx_zero] - abs(float(idx_zero) / sampling_rate - p2r_duration)
                candidate_peaks.append(idx_zero)
                candidate_peaks_scores.append(score)
        if not candidate_peaks:
            ppeaks.append(np.nan)
            continue
        ppeaks.append(candidate_peaks[np.argmax(candidate_peaks_scores)] + srch_idx_start)
    return tpeaks, ppeaks


def _dwt_delineate_tp_onsets_offsets(
    peaks,
    rpeaks,
    dwtmatr,
    sampling_rate=250,
    duration_onset=0.3,
    duration_offset=0.3,
    onset_weight=0.4,
    offset_weight=0.4,
    degree_onset=2,
    degree_offset=2,
):
    duration_onset = _dwt_adjust_parameters(rpeaks, sampling_rate, duration=duration_onset, target="duration")
    duration_offset = _dwt_adjust_parameters(rpeaks, sampling_rate, duration=duration_offset, target="duration")
    degree = _dwt_adjust_parameters(rpeaks, sampling_rate, target="degree")
    onsets = []
    offsets = []
    for i in range(len(peaks)):
        srch_idx_start = peaks[i] - int(duration_onset * sampling_rate)
        srch_idx_end = peaks[i]
        if np.isnan(srch_idx_start) or np.isnan(srch_idx_end):
            onsets.append(np.nan)
            continue
        dwt_local = dwtmatr[degree_onset + degree, srch_idx_start:srch_idx_end]
        onset_slope_peaks, __ = scipy.signal.find_peaks(dwt_local)
        if len(onset_slope_peaks) == 0:
            onsets.append(np.nan)
            continue
        epsilon_onset = onset_weight * dwt_local[onset_slope_peaks[-1]]
        if not (dwt_local[: onset_slope_peaks[-1]] < epsilon_onset).any():
            onsets.append(np.nan)
            continue
        candidate_onsets = np.where(dwt_local[: onset_slope_peaks[-1]] < epsilon_onset)[0]
        onsets.append(candidate_onsets[-1] + srch_idx_start)
    for i in range(len(peaks)):
        srch_idx_start = peaks[i]
        srch_idx_end = peaks[i] + int(duration_offset * sampling_rate)
        if np.isnan(srch_idx_start) or np.isnan(srch_idx_end):
            offsets.append(np.nan)
            continue
        dwt_local = dwtmatr[degree_offset + degree, srch_idx_start:srch_idx_end]
        offset_slope_peaks, __ = scipy.signal.find_peaks(-dwt_local)
        if len(offset_slope_peaks) == 0:
            offsets.append(np.nan)
            continue
        epsilon_offset = -offset_weight * dwt_local[offset_slope_peaks[0]]
        if not (-dwt_local[offset_slope_peaks[0] :] < epsilon_offset).any():
            offsets.append(np.nan)
            continue
        candidate_offsets = np.where(-dwt_local[offset_slope_peaks[0] :] < epsilon_offset)[0] + offset_slope_peaks[0]
        offsets.append(candidate_offsets[0] + srch_idx_start)
    return onsets, offsets


def _dwt_delineate_qrs_bounds(rpeaks, dwtmatr, ppeaks, tpeaks, qpeaks, sampling_rate=250):
    degree = _dwt_adjust_parameters(rpeaks, sampling_rate, target="degree")
    onsets = []
    for i in range(len(qpeaks)):
        srch_idx_start = ppeaks[i]
        srch_idx_end = qpeaks[i]
        if np.isnan(srch_idx_start) or np.isnan(srch_idx_end):
            onsets.append(np.nan)
            continue
        dwt_local = dwtmatr[2 + degree, srch_idx_start:srch_idx_end]
        onset_slope_peaks, __ = scipy.signal.find_peaks(-dwt_local)
        if len(onset_slope_peaks) == 0:
            onsets.append(np.nan)
            continue
        epsilon_onset = 0.5 * -dwt_local[onset_slope_peaks[-1]]
        if not (-dwt_local[: onset_slope_peaks[-1]] < epsilon_onset).any():
            onsets.append(np.nan)
            continue
        candidate_onsets = np.where(-dwt_local[: onset_slope_peaks[-1]] < epsilon_onset)[0]
        onsets.append(candidate_onsets[-1] + srch_idx_start)
    offsets = []
    for i in range(len(rpeaks)):
        srch_idx_start = rpeaks[i]
        srch_idx_end = tpeaks[i]
        if np.isnan(srch_idx_start) or np.isnan(srch_idx_end):
            offsets.append(np.nan)
            continue
        dwt_local = dwtmatr[2 + degree, srch_idx_start:srch_idx_end]
        onset_slope_peaks, __ = scipy.signal.find_peaks(dwt_local)
        if len(onset_slope_peaks) == 0:
            offsets.append(np.nan)
            continue
        epsilon_offset = 0.5 * dwt_local[onset_slope_peaks[0]]
        if not (dwt_local[onset_slope_peaks[0] :] < epsilon_offset).any():
            offsets.append(np.nan)
            continue
        candidate_offsets = np.where(dwt_local[onset_slope_peaks[0] :] < epsilon_offset)[0] + onset_slope_peaks[0]
        offsets.append(candidate_offsets[0] + srch_idx_start)
    return onsets, offsets


def _dwt_ecg_delineator(ecg, rpeaks, sampling_rate, analysis_sampling_rate=2000):
    qpeaks = []
    speaks = []
    heartbeats = ecg_segment(ecg, rpeaks, sampling_rate=sampling_rate)
    for i, rpeak in enumerate(rpeaks):
        heartbeat = heartbeats[str(i + 1)]
        R = heartbeat.index.get_loc(np.min(heartbeat.index.values[heartbeat.index.values > 0]))
        Q_index, Q = _ecg_delineator_peak_Q(rpeak, heartbeat, R)
        qpeaks.append(Q_index)
        S_index, S = _ecg_delineator_peak_S(rpeak, heartbeat)
        speaks.append(S_index)
    ecg = signal_resample(ecg, sampling_rate=sampling_rate, desired_sampling_rate=analysis_sampling_rate)
    dwtmatr = _dwt_compute_multiscales(ecg, 9)
    rpeaks_resampled = _dwt_resample_points(rpeaks, sampling_rate, analysis_sampling_rate)
    qpeaks_resampled = _dwt_resample_points(qpeaks, sampling_rate, analysis_sampling_rate)
    tpeaks, ppeaks = _dwt_delineate_tp_peaks(ecg, rpeaks_resampled, dwtmatr, sampling_rate=analysis_sampling_rate)
    qrs_onsets, qrs_offsets = _dwt_delineate_qrs_bounds(
        rpeaks_resampled, dwtmatr, ppeaks, tpeaks, qpeaks_resampled, sampling_rate=analysis_sampling_rate
    )
    ponsets, poffsets = _dwt_delineate_tp_onsets_offsets(
        ppeaks, rpeaks_resampled, dwtmatr, sampling_rate=analysis_sampling_rate
    )
    tonsets, toffsets = _dwt_delineate_tp_onsets_offsets(
        tpeaks,
        rpeaks_resampled,
        dwtmatr,
        sampling_rate=analysis_sampling_rate,
        onset_weight=0.6,
        duration_onset=0.6,
    )
    return dict(
        ECG_P_Peaks=_dwt_resample_points(ppeaks, analysis_sampling_rate, desired_sampling_rate=sampling_rate),
        ECG_P_Onsets=_dwt_resample_points(ponsets, analysis_sampling_rate, desired_sampling_rate=sampling_rate),
        ECG_P_Offsets=_dwt_resample_points(poffsets, analysis_sampling_rate, desired_sampling_rate=sampling_rate),
        ECG_Q_Peaks=qpeaks,
        ECG_R_Onsets=_dwt_resample_points(qrs_onsets, analysis_sampling_rate, desired_sampling_rate=sampling_rate),
        ECG_R_Offsets=_dwt_resample_points(qrs_offsets, analysis_sampling_rate, desired_sampling_rate=sampling_rate),
        ECG_S_Peaks=speaks,
        ECG_T_Peaks=_dwt_resample_points(tpeaks, analysis_sampling_rate, desired_sampling_rate=sampling_rate),
        ECG_T_Onsets=_dwt_resample_points(tonsets, analysis_sampling_rate, desired_sampling_rate=sampling_rate),
        ECG_T_Offsets=_dwt_resample_points(toffsets, analysis_sampling_rate, desired_sampling_rate=sampling_rate),
    )


def _prominence_scalar(values):
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        return None
    val = float(arr[0])
    if np.isnan(val):
        return None
    return val


def _prominence_ecg_delineator(ecg, rpeaks=None, sampling_rate=1000, **kwargs):
    max_qrs_interval = int(kwargs.get("max_qrs_interval", 180) * sampling_rate / 1000)
    max_pr_interval = int(kwargs.get("max_pr_interval", 300) * sampling_rate / 1000)
    max_r_rise_time = int(kwargs.get("max_r_rise_time", 120) * sampling_rate / 1000)
    typical_st_segment = int(kwargs.get("typical_st_segment", 150) * sampling_rate / 1000)
    max_p_basepoint_interval = int(kwargs.get("max_p_basepoint_interval", 100) * sampling_rate / 1000)
    max_r_basepoint_interval = int(kwargs.get("max_r_basepoint_interval", 100) * sampling_rate / 1000)
    max_t_basepoint_interval = int(kwargs.get("max_t_basepoint_interval", 200) * sampling_rate / 1000)

    waves = {
        "ECG_P_Onsets": [],
        "ECG_P_Peaks": [],
        "ECG_P_Offsets": [],
        "ECG_Q_Peaks": [],
        "ECG_R_Onsets": [],
        "ECG_R_Offsets": [],
        "ECG_S_Peaks": [],
        "ECG_T_Onsets": [],
        "ECG_T_Peaks": [],
        "ECG_T_Offsets": [],
    }

    rpeaks = np.asarray(rpeaks, dtype=int).ravel()
    rr = np.diff(rpeaks)
    rr = np.insert(rr, 0, min(rr[0], 2 * rpeaks[0]))
    rr = np.insert(rr, -1, min(rr[-1], 2 * rpeaks[-1]))

    for i in range(len(rpeaks)):
        rpeak_pos = min(int(rpeaks[i]), int(rr[i] // 2))
        left = int(rpeaks[i] - rpeak_pos)
        right = int(rpeaks[i] + rr[i + 1] // 2)
        ecg_seg = ecg[left:right]

        current_wave = {
            "ECG_R_Peaks": rpeak_pos,
        }

        local_maxima = scipy.signal.find_peaks(ecg_seg)[0]
        local_minima = scipy.signal.find_peaks(-ecg_seg)[0]
        local_extrema = np.concatenate((local_maxima, local_minima))

        weight_maxima = _calc_prominence(local_maxima, ecg_seg, current_wave["ECG_R_Peaks"])
        weight_minima = _calc_prominence(local_minima, ecg_seg, current_wave["ECG_R_Peaks"], minima=True)

        if local_extrema.size:
            _prominence_find_q_wave(weight_minima, current_wave, max_r_rise_time)
            _prominence_find_s_wave(ecg_seg, weight_minima, current_wave, max_qrs_interval)
            _prominence_find_p_wave(local_maxima, weight_maxima, current_wave, max_pr_interval)
            _prominence_find_t_wave(
                local_extrema,
                (weight_minima + weight_maxima),
                current_wave,
                typical_st_segment,
            )
            _prominence_find_on_offsets(
                ecg_seg,
                sampling_rate,
                local_minima,
                current_wave,
                max_p_basepoint_interval,
                max_r_basepoint_interval,
                max_t_basepoint_interval,
            )

        for key, wave in waves.items():
            if key in current_wave:
                wave.append(int(current_wave[key] + left))
            else:
                wave.append(np.nan)

    return waves


def _calc_prominence(peaks, sig, Rpeak=None, minima=False):
    """Returns an array of the same length as sig with prominences computed for the provided peaks.

    Prominence of the R-peak is excluded if the R-peak position is given.
    """
    w = np.zeros_like(sig)

    if len(peaks) < 1:
        return w
    _sig = -sig if minima else sig
    w[peaks] = scipy.signal.peak_prominences(_sig, peaks)[0]
    if Rpeak is not None and 0 <= int(Rpeak) < w.size:
        w[int(Rpeak)] = 0
    return w


def _prominence_find_q_wave(weight_minima, current_wave, max_r_rise_time):
    if "ECG_R_Peaks" not in current_wave:
        return
    q_bound = max(current_wave["ECG_R_Peaks"] - max_r_rise_time, 0)
    region = weight_minima[q_bound : current_wave["ECG_R_Peaks"]]
    if region.size == 0:
        return
    current_wave["ECG_Q_Peaks"] = int(np.argmax(region) + q_bound)


def _prominence_find_s_wave(sig, weight_minima, current_wave, max_qrs_interval):
    if "ECG_Q_Peaks" not in current_wave:
        return
    s_bound = current_wave["ECG_Q_Peaks"] + max_qrs_interval
    region = weight_minima[current_wave["ECG_R_Peaks"] : s_bound]
    if region.size == 0:
        return
    s_wave = int(np.argmax(region > 0) + current_wave["ECG_R_Peaks"])
    current_wave["ECG_S_Peaks"] = (
        int(np.argmin(sig[current_wave["ECG_R_Peaks"] : s_bound]) + current_wave["ECG_R_Peaks"])
        if s_wave == current_wave["ECG_R_Peaks"]
        else s_wave
    )


def _prominence_find_p_wave(local_maxima, weight_maxima, current_wave, max_pr_interval):
    if "ECG_Q_Peaks" not in current_wave:
        return
    p_candidates = local_maxima[
        (current_wave["ECG_Q_Peaks"] - max_pr_interval <= local_maxima) & (local_maxima <= current_wave["ECG_Q_Peaks"])
    ]
    if p_candidates.size:
        current_wave["ECG_P_Peaks"] = int(p_candidates[np.argmax(weight_maxima[p_candidates])])


def _prominence_find_t_wave(local_extrema, weight_extrema, current_wave, typical_st_segment):
    if "ECG_S_Peaks" not in current_wave:
        return
    t_candidates = local_extrema[(current_wave["ECG_S_Peaks"] + typical_st_segment <= local_extrema)]
    if t_candidates.size:
        current_wave["ECG_T_Peaks"] = int(t_candidates[np.argmax(weight_extrema[t_candidates])])


def _prominence_find_on_offsets(
    sig,
    sampling_rate,
    local_minima,
    current_wave,
    max_p_basepoint_interval,
    max_r_basepoint_interval,
    max_t_basepoint_interval,
):
    if "ECG_P_Peaks" in current_wave:
        _, p_on, p_off = scipy.signal.peak_prominences(
            sig, [current_wave["ECG_P_Peaks"]], wlen=max_p_basepoint_interval
        )
        p_on0 = _prominence_scalar(p_on)
        p_off0 = _prominence_scalar(p_off)
        if p_on0 is not None:
            current_wave["ECG_P_Onsets"] = p_on0
        if p_off0 is not None:
            current_wave["ECG_P_Offsets"] = p_off0

    if "ECG_T_Peaks" in current_wave:
        p = -1 if np.isin(current_wave["ECG_T_Peaks"], local_minima) else 1
        _, t_on, t_off = scipy.signal.peak_prominences(
            p * sig, [current_wave["ECG_T_Peaks"]], wlen=max_t_basepoint_interval
        )
        t_on0 = _prominence_scalar(t_on)
        t_off0 = _prominence_scalar(t_off)
        if t_on0 is not None:
            current_wave["ECG_T_Onsets"] = t_on0
        if t_off0 is not None:
            current_wave["ECG_T_Offsets"] = t_off0

    r_pos = _correct_peak(sig, sampling_rate, current_wave["ECG_R_Peaks"])
    _, r_on, r_off = scipy.signal.peak_prominences(sig, [r_pos], wlen=max_r_basepoint_interval)
    r_on0 = _prominence_scalar(r_on)
    r_off0 = _prominence_scalar(r_off)
    if r_on0 is not None:
        current_wave["ECG_R_Onsets"] = r_on0
    if r_off0 is not None:
        current_wave["ECG_R_Offsets"] = r_off0


def _correct_peak(sig, fs, peak, window=0.02):
    """Correct peak towards local maxima within provided window."""
    left = int(peak) - int(window * fs)
    right = int(peak) + int(window * fs)
    if len(sig[left:right]) > 0:
        return int(np.argmax(sig[left:right]) + left)
    return int(peak)


def ecg_delineate(
    ecg_cleaned,
    rpeaks=None,
    sampling_rate=1000,
    method="dwt",
    show=False,
    show_type="peaks",
    check=False,
    **kwargs,
):
    del show, show_type, check
    ecg_cleaned = as_vector(ecg_cleaned)
    if rpeaks is None:
        rpeaks = ecg_findpeaks(ecg_cleaned, sampling_rate=sampling_rate)["ECG_R_Peaks"]
    if isinstance(rpeaks, dict):
        rpeaks = rpeaks["ECG_R_Peaks"]
    rpeaks = np.asarray(rpeaks, dtype=float).ravel()
    method = str(method).lower()
    if method in ["peak", "peaks", "derivative", "gradient"]:
        waves = _ecg_delineator_peak(ecg_cleaned, rpeaks=rpeaks, sampling_rate=sampling_rate)
    elif method in ["dwt", "discrete wavelet transform"]:
        waves = _dwt_ecg_delineator(ecg_cleaned, rpeaks, sampling_rate=sampling_rate)
    elif method in ["prominence", "peak-prominence", "emrich", "emrich2024"]:
        waves = _prominence_ecg_delineator(
            ecg_cleaned, rpeaks=rpeaks, sampling_rate=sampling_rate, **kwargs
        )
    else:
        raise ValueError("ecg_delineate(): 'method' should be one of 'peak', 'dwt', or 'prominence'.")
    for _, value in waves.items():
        if value and value[-1] >= len(ecg_cleaned):
            value[-1] = np.nan
    waves_sanitized = {}
    for feature, values in waves.items():
        waves_sanitized[feature] = [x for x in values if x > 0 or np.isnan(x)]
    return None, waves_sanitized
