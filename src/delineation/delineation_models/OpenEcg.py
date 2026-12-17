"""OpenECG layered-codec delineator (vitaldb/openecg, Apache-2.0).

Maps per-sample frame classes to the NeuroKit IDelineator contract. The
bundled ``codec_v6_int8.onnx`` was trained on LUDB/QTDB (and other expert
sets); LUDB-based numbers are optimistic. See ``OPEN_ECG.md``.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from delineation.errors import DelineatorInferenceError, DelineatorUnavailable, DelineatorUnverified
from delineation.delineation_models.GroundTruthLudb import (
    INTERFACE_KEYS,
    derive_q_s_peaks,
)
from delineation.delineation_models.neurokit_base import NeuroKitDelineator
from delineation.delineation_utils import (
    BASELINE_FALLBACK_KEY,
    BASELINE_FALLBACK_QRS_ONSET,
    Signal,
    aligned_features_to_heartbeat_list,
    qrs_anchored_spans,
    stamp_segmentation,
)
from delineation.fiducial_order import apply_fiducial_order_check, format_violation_counts
from delineation.wave_runs import (
    FRAME_P,
    FRAME_QRS,
    FRAME_T,
    OPENECG_FS,
    consensus_qrs_runs,
    contiguous_runs,
    fold_paced_qrs,
    merge_fragments_into_consensus,
    pair_waves_to_qrs,
    peak_from_baseline_deviation,
    resample_to_hz,
)

OPENECG_STRATEGY = "OpenEcg"
USED_STRATEGY_KEY = "delineation_strategy"
# The only InferenceSession in the process is built here, from the hashed bytes.
GRAPH_OPTIMIZATION_LEVEL = "ORT_ENABLE_BASIC"
SESSION_THREADS = 1
SESSION_PROVIDER = "CPUExecutionProvider"
PACKAGE_RESOURCE = "models/codec_v6_int8.onnx"
CODEC_WINDOW = 5000

_MODEL: Any = None
_MODEL_LOCK = threading.Lock()


def openecg_imports_ok() -> bool:
    """True when ``openecg`` and ``onnxruntime`` both import."""
    try:
        import openecg  # noqa: F401

        from delineation.ort_import import import_onnxruntime

        import_onnxruntime()
    except ImportError:
        return False
    return True


def read_bundled_onnx_bytes() -> bytes:
    """Exact-case resource. These are the bytes the session and the pin both see."""
    from importlib.resources import files

    return files("openecg").joinpath(PACKAGE_RESOURCE).read_bytes()


def build_openecg_session(model_bytes: bytes) -> Any:
    """Own ``InferenceSession``: one thread, sequential, ``ORT_ENABLE_BASIC``, CPU."""
    from delineation.ort_import import check_amx_refused, import_onnxruntime

    ort = import_onnxruntime()
    check_amx_refused(OPENECG_STRATEGY)
    options = ort.SessionOptions()
    options.intra_op_num_threads = SESSION_THREADS
    options.inter_op_num_threads = SESSION_THREADS
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(
        model_bytes,
        sess_options=options,
        providers=[SESSION_PROVIDER],
    )


class PinnedOnnxCodec:
    """Same pre- and post-processing as ``OnnxCodec``, on our session. Batch stays 1."""

    SEQ = CODEC_WINDOW

    def __init__(self, session: Any) -> None:
        self._sess = session
        self._inp = session.get_inputs()[0].name
        names = [item.name for item in session.get_outputs()]
        self._idx = {head: next(index for index, name in enumerate(names) if head in name) for head in ("frame", "beat", "rhythm")}

    def encode(self, signal: np.ndarray, fs: int = 500) -> Any:
        from openecg.deploy import rank_normalize
        from openecg.eval import ALL_SUPER_QRS_CLASSES, SUPER_OTHER
        from openecg.layered import LayeredCodec

        series = np.asarray(signal, dtype=np.float32).ravel()
        count = int(series.size)
        normalized = np.asarray(rank_normalize(series), dtype=np.float32)
        if normalized.size >= self.SEQ:
            window = normalized[: self.SEQ]
        else:
            window = np.zeros(self.SEQ, dtype=np.float32)
            window[: normalized.size] = normalized
        batch = window[None, :].astype(np.float32)
        if int(batch.shape[0]) != 1:
            from delineation.errors import DelineatorInferenceError

            raise DelineatorInferenceError("OpenECG inference stays at batch size 1")
        outputs = self._sess.run(None, {self._inp: batch})

        def _arg(head: str, keep: int) -> np.ndarray:
            chosen = outputs[self._idx[head]][0].argmax(-1).astype(np.uint8)
            return chosen[:keep]

        frame = _arg("frame", min(count, self.SEQ))
        beat = _arg("beat", min(count, self.SEQ))
        rhythm = _arg("rhythm", min(count, self.SEQ))
        if count > self.SEQ:
            pad = count - self.SEQ
            frame = np.concatenate([frame, np.full(pad, SUPER_OTHER, np.uint8)])
            beat = np.concatenate([beat, np.zeros(pad, np.uint8)])
            rhythm = np.concatenate([rhythm, np.zeros(pad, np.uint8)])
        qrs_mask = np.isin(frame, ALL_SUPER_QRS_CLASSES)
        beat = np.where(qrs_mask, beat, 0).astype(np.uint8)
        channels = np.stack([frame, beat, rhythm], axis=0)
        return LayeredCodec(fs=int(fs), channels=channels)


def load_openecg_model() -> PinnedOnnxCodec:
    """Load the bundled codec once. A missing runtime is a typed refusal, not a fallback."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        from delineation.errors import DelineatorRefusal, DelineatorUnavailable
        from delineation.openecg_pin import hashed_model_bytes, require_verified

        require_verified(OPENECG_STRATEGY)
        try:
            from delineation.ort_import import import_onnxruntime

            import_onnxruntime()
        except ImportError as exc:
            raise DelineatorUnavailable(
                "onnxruntime is not installed; OpenECG is unavailable",
                strategy=OPENECG_STRATEGY,
            ) from exc
        try:
            session = build_openecg_session(hashed_model_bytes())
        except DelineatorRefusal:
            raise
        except Exception as exc:
            raise DelineatorUnavailable(
                f"OpenECG model bytes are not available: {exc}",
                strategy=OPENECG_STRATEGY,
            ) from exc
        _MODEL = PinnedOnnxCodec(session)
        return _MODEL


def reset_openecg_model() -> None:
    """Drop the cached ONNX session (tests)."""
    global _MODEL
    with _MODEL_LOCK:
        _MODEL = None


def empty_lead_features(n_beats: int = 0) -> Dict[str, np.ndarray]:
    return {key: np.full(int(n_beats), np.nan, dtype=float) for key in INTERFACE_KEYS}


def infer_lead_frame(lead_mV: np.ndarray, sampling_rate: int, model: Any | None = None) -> np.ndarray:
    """Per-sample OpenECG frame at the *original* sampling rate. One window at a time."""
    from delineation.errors import DelineatorInferenceError
    from openecg.layered import encode_stream

    series = np.asarray(lead_mV, dtype=float).ravel()
    src_fs = int(sampling_rate)
    src_len = int(series.size)
    if src_len == 0:
        return np.array([], dtype=np.int16)
    codec_model = load_openecg_model() if model is None else model
    if src_fs == OPENECG_FS:
        frame = fold_paced_qrs(np.asarray(encode_stream(series, fs=OPENECG_FS, model=codec_model).frame))
        if src_len and int(np.count_nonzero(frame)) == 0 and _signal_is_nonflat(series):
            raise DelineatorInferenceError("all-zero frames are not valid output")
        return _match_length(frame, src_len)
    resampled = resample_to_hz(series, src_fs, OPENECG_FS)
    if int(np.asarray(resampled).size) == 0:
        raise DelineatorInferenceError("all-zero frames from an empty resample are not valid output")
    frame_500 = fold_paced_qrs(
        np.asarray(encode_stream(resampled, fs=OPENECG_FS, model=codec_model).frame)
    )
    if int(frame_500.size) == 0:
        raise DelineatorInferenceError("all-zero frames from an empty resample are not valid output")
    n_500 = int(frame_500.size)
    dest_index = np.clip(
        np.round(np.arange(src_len, dtype=float) * OPENECG_FS / float(src_fs)).astype(int),
        0,
        n_500 - 1,
    )
    mapped = np.asarray(frame_500[dest_index], dtype=np.int16)
    if int(np.count_nonzero(mapped)) == 0 and _signal_is_nonflat(series):
        raise DelineatorInferenceError("all-zero frames are not valid output")
    return _match_length(mapped, src_len)


def _signal_is_nonflat(series: np.ndarray) -> bool:
    values = np.asarray(series, dtype=float).ravel()
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return False
    return float(np.max(finite) - np.min(finite)) > 0.0


def _match_length(frame: np.ndarray, n: int) -> np.ndarray:
    from delineation.errors import DelineatorInferenceError

    arr = np.asarray(frame, dtype=np.int16).ravel()
    if n <= 0:
        return np.array([], dtype=np.int16)
    if abs(int(arr.size) - int(n)) > 1:
        raise DelineatorInferenceError(
            f"OpenECG frame length {int(arr.size)} does not match {int(n)} samples"
        )
    if arr.size == n:
        return arr
    if arr.size > n:
        return arr[:n]
    out = np.zeros(n, dtype=np.int16)
    out[: arr.size] = arr
    return out


def _pack_run(
    signal: np.ndarray,
    run: tuple[int, int] | None,
) -> tuple[int, int, int] | None:
    if run is None:
        return None
    start, end = int(run[0]), int(run[1])
    peak = peak_from_baseline_deviation(signal, start, end)
    return start, peak, end


def features_from_frames(
    signal: Signal,
    frames_by_lead: Mapping[str, np.ndarray],
    vote_leads: Sequence[str] | None = None,
    consensus: Sequence[tuple[int, int]] | None = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build the NeuroKit feature dict from per-lead class frames.

    Every lead's arrays have one row per consensus beat. A missing wave is
    NaN so beat indexes stay aligned across leads.
    """
    qrs_masks = {
        lead: np.asarray(frame) == FRAME_QRS for lead, frame in frames_by_lead.items()
    }
    if vote_leads is None:
        vote_leads = [lead for lead in NeuroKitDelineator.R_VOTE_LEAD_PRIORITY if lead in qrs_masks]
    if consensus is None:
        consensus = consensus_qrs_runs(qrs_masks, vote_leads)
    else:
        consensus = list(consensus)
    n_beats = len(consensus)
    features: Dict[str, Dict[str, np.ndarray]] = {}
    for lead, frame in frames_by_lead.items():
        series = np.asarray(signal["channels"][lead], dtype=float).ravel()
        packed = empty_lead_features(n_beats)
        p_runs = contiguous_runs(frame, FRAME_P)
        qrs_fragments = contiguous_runs(frame, FRAME_QRS)
        t_runs = contiguous_runs(frame, FRAME_T)
        qrs_merged = merge_fragments_into_consensus(qrs_fragments, consensus)
        beats = pair_waves_to_qrs(p_runs, qrs_merged, t_runs, consensus=consensus)
        q_by_beat = np.full(n_beats, np.nan, dtype=float)
        s_by_beat = np.full(n_beats, np.nan, dtype=float)
        for index, (p_run, qrs_run, t_run) in enumerate(beats):
            qrs = _pack_run(series, qrs_run)
            if qrs is not None:
                onset, peak, offset = qrs
                packed["R_onsets"][index] = onset
                packed["R_peaks"][index] = peak
                packed["R_offsets"][index] = offset
                q_peaks, s_peaks = derive_q_s_peaks(series, [onset], [peak], [offset])
                if q_peaks:
                    q_by_beat[index] = q_peaks[0]
                if s_peaks:
                    s_by_beat[index] = s_peaks[0]
            p_pts = _pack_run(series, p_run)
            if p_pts is not None:
                packed["P_onsets"][index] = p_pts[0]
                packed["P_peaks"][index] = p_pts[1]
                packed["P_offsets"][index] = p_pts[2]
            t_pts = _pack_run(series, t_run)
            if t_pts is not None:
                packed["T_onsets"][index] = t_pts[0]
                packed["T_peaks"][index] = t_pts[1]
                packed["T_offsets"][index] = t_pts[2]
        packed["Q_peaks"] = q_by_beat
        packed["S_peaks"] = s_by_beat
        features[lead] = packed
    return features


def stamp_used_strategy(
    signal: Signal,
    strategy: str,
    baseline_fallback: str | None = None,
) -> Signal:
    metadata = dict(signal.get("metadata") or {})
    metadata[USED_STRATEGY_KEY] = str(strategy)
    if baseline_fallback:
        metadata[BASELINE_FALLBACK_KEY] = str(baseline_fallback)
    else:
        metadata.pop(BASELINE_FALLBACK_KEY, None)
    signal["metadata"] = metadata
    return signal


def used_strategy_from_signal(signal: Signal | None, requested: str) -> str:
    if not isinstance(signal, dict):
        return str(requested)
    metadata = signal.get("metadata") if isinstance(signal.get("metadata"), dict) else {}
    used = str((metadata or {}).get(USED_STRATEGY_KEY) or "").strip()
    return used or str(requested)


class OpenEcgDelineator(NeuroKitDelineator):
    """IDelineator from OpenECG frame classes. A load failure is a typed refusal."""

    def __init__(self) -> None:
        from delineation.openecg_pin import require_verified

        require_verified(OPENECG_STRATEGY)
        super().__init__()

    def get_ecg_parameters(
        self, signal: Signal
    ) -> Tuple[Signal, Dict[str, Dict[str, np.ndarray]], list[tuple[int, int]]]:
        """Clean, infer, and return features plus this call's consensus runs.

        The consensus list is a local value. ``delineate`` uses the list from
        this return and does not keep it on the instance.
        """
        to_clean: Signal = {
            "sampling_rate": int(signal["sampling_rate"]),
            "channels": {lead: np.asarray(values).copy() for lead, values in signal["channels"].items()},
        }
        if signal.get("metadata"):
            to_clean["metadata"] = dict(signal["metadata"])
        clean_signal: Signal = self._clean_signal(to_clean)
        model = load_openecg_model()
        frames: Dict[str, np.ndarray] = {}
        fs = int(clean_signal["sampling_rate"])
        for lead, series in clean_signal["channels"].items():
            frames[lead] = infer_lead_frame(np.asarray(series), fs, model=model)
        vote_leads = self._select_vote_leads({lead: {} for lead in frames})
        qrs_masks = {lead: np.asarray(frame) == FRAME_QRS for lead, frame in frames.items()}
        consensus = list(consensus_qrs_runs(qrs_masks, vote_leads))
        features = features_from_frames(
            clean_signal, frames, vote_leads, consensus=consensus
        )
        return clean_signal, features, consensus

    def _anchors_from_consensus(
        self,
        consensus: Sequence[tuple[int, int]],
        features: Dict[str, Dict[str, np.ndarray]],
    ) -> list[int]:
        """Median per-lead R at each consensus row, else the run midpoint."""
        anchors: list[int] = []
        for index, run in enumerate(consensus):
            peaks: list[float] = []
            for feats in features.values():
                r_peaks = np.asarray(feats.get("R_peaks", []), dtype=float).ravel()
                if index < r_peaks.size and np.isfinite(r_peaks[index]):
                    peaks.append(float(r_peaks[index]))
            if peaks:
                anchors.append(int(round(float(np.median(peaks)))))
            else:
                anchors.append((int(run[0]) + int(run[1])) // 2)
        return anchors

    def delineate(self, signal: Signal):
        try:
            fs = max(1, int(signal["sampling_rate"]))
            channel_lengths = [
                int(np.asarray(values).shape[0]) for values in signal["channels"].values()
            ]
            n_samples = max(channel_lengths) if channel_lengths else 0
            print(
                f"[delineate] {0.0:.3f}–{n_samples / fs:.3f} s "
                f"({n_samples} samples @ {fs} Hz)",
                flush=True,
            )
            clean_signal, features, consensus = self.get_ecg_parameters(signal)
            consensus = list(consensus or [])
            anchors = self._anchors_from_consensus(consensus, features) if consensus else []
            spans = qrs_anchored_spans(anchors, n_samples)
            if anchors:
                beats = aligned_features_to_heartbeat_list(
                    features,
                    spans,
                    baseline_fallback=BASELINE_FALLBACK_QRS_ONSET,
                    anchors=anchors,
                )
            else:
                beats = []
            violation_counts = apply_fiducial_order_check(beats)
            metadata = dict(clean_signal.get("metadata") or {})
            metadata["fiducial_order_violations"] = dict(violation_counts)
            clean_signal["metadata"] = metadata
            stamp_segmentation(
                clean_signal,
                produced_fiducials=INTERFACE_KEYS,
                lead_status={str(lead): "delineated" for lead in features},
                anchors=anchors,
            )
            print(f"[delineate] heartbeats found: {len(beats)}", flush=True)
            print(
                f"[delineate] fiducial-order violations: {format_violation_counts(violation_counts)}",
                flush=True,
            )
            return stamp_used_strategy(
                clean_signal, OPENECG_STRATEGY, baseline_fallback=BASELINE_FALLBACK_QRS_ONSET
            ), beats
        except (DelineatorUnavailable, DelineatorUnverified, DelineatorInferenceError):
            raise
        except Exception as exc:
            raise DelineatorInferenceError(str(exc)) from exc
