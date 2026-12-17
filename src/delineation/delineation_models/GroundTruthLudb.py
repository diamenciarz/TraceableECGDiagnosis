"""LUDB cardiologist fiducials as an IDelineator, with optional seeded jitter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from delineation.delineation_models.neurokit_base import NeuroKitDelineator
from delineation.delineation_utils import EXPERT_BLOCK_KEY, Signal
from ecgpipeline.content_hash import expert_delineation_block
from ecgpipeline.paths import (
    UPLOADED_LABEL_FILENAME,
    UPLOADED_SIGNAL_FILENAME,
)
from symptom_detection.beat_ir import HeartbeatRecord

HUMAN_FIDUCIAL_KEYS: tuple[str, ...] = (
    "P_onsets",
    "P_peaks",
    "P_offsets",
    "R_onsets",
    "R_peaks",
    "R_offsets",
    "T_onsets",
    "T_peaks",
    "T_offsets",
)

INTERFACE_KEYS: tuple[str, ...] = HUMAN_FIDUCIAL_KEYS + ("Q_peaks", "S_peaks")

_WAVE_TRIPLES: tuple[tuple[str, str, str], ...] = (
    ("P_onsets", "P_peaks", "P_offsets"),
    ("R_onsets", "R_peaks", "R_offsets"),
    ("T_onsets", "T_peaks", "T_offsets"),
)

_LEAD_ALIASES = {
    "i": "I",
    "ii": "II",
    "iii": "III",
    "avr": "aVR",
    "avl": "aVL",
    "avf": "aVF",
    "AVR": "aVR",
    "AVL": "aVL",
    "AVF": "aVF",
}


def canonicalize_lead_name(name: str) -> str:
    key = str(name).strip()
    if key in _LEAD_ALIASES:
        return _LEAD_ALIASES[key]
    lowered = key.lower()
    if lowered in _LEAD_ALIASES:
        return _LEAD_ALIASES[lowered]
    if len(lowered) == 2 and lowered[0] == "v" and lowered[1] in "123456":
        return lowered.upper()
    return key


def _u32_from_text(text: str) -> int:
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, "little") % (2**32)


def _as_int_list(raw: Any) -> list[int]:
    if raw is None:
        return []
    values: list[int] = []
    for item in list(raw):
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if number != number:  # NaN
            continue
        values.append(int(round(number)))
    return values


def _empty_lead() -> Dict[str, np.ndarray]:
    return {key: np.array([], dtype=int) for key in INTERFACE_KEYS}


def offset_rng(seed: int, record_id: str, lead: str) -> np.random.Generator:
    """Independent RNG for one (seed, record, lead)."""
    sequence = np.random.SeedSequence([int(seed), _u32_from_text(record_id), _u32_from_text(lead)])
    return np.random.default_rng(sequence)


def apply_fiducial_offsets(
    lead_features: Dict[str, list[int]],
    *,
    offset_samples: int,
    rng: np.random.Generator,
    n_samples: int,
) -> Dict[str, list[int]]:
    """Independent integer jitter, then sort each onset/peak/offset triple."""
    lo = 0
    hi = max(0, int(n_samples) - 1)
    shifted: Dict[str, list[int]] = {}
    span = int(offset_samples)
    for key in HUMAN_FIDUCIAL_KEYS:
        points = list(lead_features.get(key) or [])
        if span <= 0 or not points:
            shifted[key] = points
            continue
        deltas = rng.integers(-span, span, size=len(points), endpoint=True)
        shifted[key] = [min(hi, max(lo, int(sample) + int(delta))) for sample, delta in zip(points, deltas)]
    if span <= 0:
        return shifted
    for onset_key, peak_key, offset_key in _WAVE_TRIPLES:
        onsets = shifted.get(onset_key) or []
        peaks = shifted.get(peak_key) or []
        offsets = shifted.get(offset_key) or []
        n = min(len(onsets), len(peaks), len(offsets))
        for index in range(n):
            ordered = sorted((onsets[index], peaks[index], offsets[index]))
            onsets[index], peaks[index], offsets[index] = ordered
        shifted[onset_key] = onsets
        shifted[peak_key] = peaks
        shifted[offset_key] = offsets
    return shifted


def window_fiducials(
    lead_features: Dict[str, list[int]],
    *,
    window_start: int,
    n_window: int,
) -> Dict[str, list[int]]:
    start = int(window_start)
    end = start + int(n_window)
    converted: Dict[str, list[int]] = {}
    for key in HUMAN_FIDUCIAL_KEYS:
        converted[key] = [int(sample) - start for sample in (lead_features.get(key) or []) if start <= int(sample) < end]
    return converted


def derive_q_s_peaks(
    lead_signal: np.ndarray,
    r_onsets: list[int],
    r_peaks: list[int],
    r_offsets: list[int],
) -> tuple[list[int], list[int]]:
    """Argmin in (R_onset, R_peak) and (R_peak, R_offset) on the given lead."""
    samples = np.asarray(lead_signal)
    n = int(samples.shape[0])
    q_peaks: list[int] = []
    s_peaks: list[int] = []
    count = min(len(r_onsets), len(r_peaks), len(r_offsets))
    for index in range(count):
        onset = int(r_onsets[index])
        peak = int(r_peaks[index])
        offset = int(r_offsets[index])
        q_start = max(0, onset)
        q_end = min(n, peak)
        if q_end > q_start:
            q_peaks.append(int(q_start + int(np.argmin(samples[q_start:q_end]))))
        s_start = max(0, peak + 1)
        s_end = min(n, offset + 1)
        if s_end > s_start:
            s_peaks.append(int(s_start + int(np.argmin(samples[s_start:s_end]))))
    return q_peaks, s_peaks


def _parse_signal_id(signal_id: str) -> tuple[str, str] | None:
    rest = str(signal_id).split(":", 1)[-1].replace("\\", "/").strip("/")
    parts = [part for part in rest.split("/") if part]
    if len(parts) != 2:
        return None
    return parts[0], Path(parts[1]).stem


def _recording_dir_from_path(path: Path) -> Path | None:
    resolved = Path(path).expanduser()
    if resolved.is_file():
        if resolved.name in {UPLOADED_LABEL_FILENAME, UPLOADED_SIGNAL_FILENAME}:
            return resolved.parent
        if resolved.suffix.lower() == ".json":
            return resolved.parent
        if resolved.suffix.lower() == ".npy":
            return resolved.parent
        return None
    if resolved.is_dir() and (resolved / UPLOADED_LABEL_FILENAME).is_file():
        return resolved
    return None


def _lead_ii_fingerprint(channels: Dict[str, np.ndarray]) -> tuple[Any, ...] | None:
    if not channels:
        return None
    lead_name = "II" if "II" in channels else sorted(channels)[0]
    arr = np.asarray(channels[lead_name], dtype=np.float64).ravel()
    if arr.size == 0:
        return None
    head = tuple(np.round(arr[:4], 8).tolist())
    tail = tuple(np.round(arr[-4:], 8).tolist())
    return (lead_name, int(arr.size), head, tail, float(np.round(arr.mean(), 10)))


class LudbRecordRef:
    __slots__ = ("record_id", "folder", "label_path", "n_samples")

    def __init__(self, record_id: str, folder: Path, label: dict[str, Any]):
        self.record_id = str(record_id)
        self.folder = Path(folder)
        self.label_path = self.folder / UPLOADED_LABEL_FILENAME
        self.n_samples = int(label.get("n_samples") or 0)


def _ludb_record_roots() -> list[Path]:
    """Dataset records first, then the pre-migration uploaded tree."""
    from ecgpipeline import paths as pathmod

    roots: list[Path] = []
    dataset_records = pathmod.DATASETS_ROOT / "ludb" / "records"
    if dataset_records.is_dir():
        roots.append(dataset_records)
    uploaded = pathmod.UPLOADED_ROOT / "ludb"
    if uploaded.is_dir():
        roots.append(uploaded)
    return roots


def ludb_recording_dir(record_id: str) -> Path:
    name = str(record_id)
    for root in _ludb_record_roots():
        candidate = root / name
        if (candidate / UPLOADED_LABEL_FILENAME).is_file():
            return candidate
    from ecgpipeline import paths as pathmod

    return pathmod.UPLOADED_ROOT / "ludb" / name


def load_ludb_label(folder: Path) -> dict[str, Any]:
    path = Path(folder) / UPLOADED_LABEL_FILENAME
    if not path.is_file():
        raise ValueError(f"GroundTruthLudb: missing {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"GroundTruthLudb: {path} is not a JSON object")
    return payload


def resolve_ludb_record(signal: Signal) -> tuple[LudbRecordRef, dict[str, Any], int]:
    """Return (ref, label.json dict, window_start_sample)."""
    meta = signal.get("metadata") if isinstance(signal.get("metadata"), dict) else {}
    window_start = int(meta.get("window_start_sample") or 0)
    dataset = str(meta.get("dataset") or "").strip()
    record_id = meta.get("record_id")
    if record_id is not None and str(record_id).strip():
        record_id = str(record_id).strip()
    else:
        record_id = None

    if not record_id and meta.get("signal_id"):
        parsed = _parse_signal_id(str(meta["signal_id"]))
        if parsed:
            dataset = dataset or parsed[0]
            record_id = parsed[1]

    folder: Path | None = None
    for key in ("label_path", "source_path"):
        raw = meta.get(key)
        if not raw:
            continue
        folder = _recording_dir_from_path(Path(str(raw)))
        if folder is not None:
            break

    if dataset and dataset.lower() not in {"ludb", ""}:
        raise ValueError(
            f"GroundTruthLudb only accepts LUDB recordings, got dataset={dataset!r} "
            f"(record_id={record_id!r})."
        )

    if folder is None and record_id:
        candidate = ludb_recording_dir(record_id)
        if (candidate / UPLOADED_LABEL_FILENAME).is_file():
            folder = candidate

    if folder is None:
        folder = _lookup_ludb_by_signal(signal)
        window_start = int(meta.get("window_start_sample") or 0)

    if folder is None:
        n_samples = 0
        if signal.get("channels"):
            n_samples = int(np.asarray(next(iter(signal["channels"].values()))).shape[0])
        raise ValueError(
            "GroundTruthLudb: this Signal is not a LUDB record. Pass metadata with "
            "dataset='ludb' and record_id (and window_start_sample when the array is a "
            "slice), or a source_path to data/datasets/ludb/records/<id>/ "
            "or data/uploaded/ludb/<id>/. "
            f"Got metadata={dict(meta)!r}, n_samples={n_samples}."
        )

    label = load_ludb_label(folder)
    if EXPERT_BLOCK_KEY in meta:
        # STA-291: the caller loaded the fiducials the key was computed from.
        # The block is per call, on this Signal. The shared instance never holds it.
        label = {**label, "delineation": expert_delineation_block({"delineation": meta[EXPERT_BLOCK_KEY]})}
    resolved_id = str(label.get("record_id") or record_id or folder.name)
    if str(label.get("dataset") or "ludb").lower() not in {"ludb", ""}:
        raise ValueError(
            f"GroundTruthLudb: {folder} is dataset={label.get('dataset')!r}, not ludb."
        )
    n_full = int(label.get("n_samples") or 0)
    ref = LudbRecordRef(resolved_id, folder, label)
    if n_full:
        ref.n_samples = n_full
    return ref, label, window_start


def _lookup_ludb_by_signal(signal: Signal) -> Path | None:
    channels = signal.get("channels") or {}
    needle = _lead_ii_fingerprint(channels)
    if needle is None:
        return None
    lead_name, n_samples, _head, _tail, _mean = needle
    roots = _ludb_record_roots()
    if not roots:
        return None
    probe = np.asarray(channels[lead_name], dtype=np.float64).ravel()
    # Full-record match only: a slice cannot equal a stored 5000-sample lead.
    folders = []
    for root in roots:
        folders.extend(sorted(root.iterdir(), key=lambda path: path.name))
    for folder in folders:
        npy = folder / UPLOADED_SIGNAL_FILENAME
        label_path = folder / UPLOADED_LABEL_FILENAME
        if not npy.is_file() or not label_path.is_file():
            continue
        try:
            stored = np.load(npy, allow_pickle=False)
        except (OSError, ValueError):
            continue
        if stored.ndim != 2:
            continue
        labels = json.loads(label_path.read_text(encoding="utf-8"))
        names = [canonicalize_lead_name(name) for name in labels.get("channels") or []]
        if lead_name not in names:
            continue
        row = names.index(lead_name)
        if stored.shape[0] == len(names):
            series = np.asarray(stored[row], dtype=np.float64).ravel()
        elif stored.shape[1] == len(names):
            series = np.asarray(stored[:, row], dtype=np.float64).ravel()
        else:
            continue
        if series.shape[0] != n_samples:
            continue
        if series.shape[0] == probe.shape[0] and np.array_equal(series, probe):
            return folder
    return None


class GroundTruthLudbDelineator(NeuroKitDelineator):
    """Replay LUDB human fiducials; optional independent ±offset_ms jitter."""

    PRODUCED_FIDUCIALS = INTERFACE_KEYS
    # Expert lists are independent. Equal lengths are not an index alignment.
    ASSOCIATE_BY_POSITION = True

    def __init__(self, offset_ms: float = 0.0, seed: int = 0):
        super().__init__()
        self.offset_ms = float(offset_ms)
        self.seed = int(seed)

    def _offset_samples(self, sampling_rate: int) -> int:
        if self.offset_ms == 0:
            return 0
        return int(round(float(self.offset_ms) * float(sampling_rate) / 1000.0))

    def _features_from_label(
        self,
        signal: Signal,
        label: dict[str, Any],
        record_id: str,
        window_start: int,
        n_full: int,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        sampling_rate = int(signal["sampling_rate"])
        offset_samples = self._offset_samples(sampling_rate)
        raw_delineation = expert_delineation_block(label)
        features: Dict[str, Dict[str, np.ndarray]] = {}
        for lead, series in signal["channels"].items():
            n_window = int(np.asarray(series).shape[0])
            canonical = canonicalize_lead_name(lead)
            human = raw_delineation.get(lead)
            if human is None:
                human = raw_delineation.get(canonical)
            lead_lists = {
                key: _as_int_list((human or {}).get(key))
                for key in HUMAN_FIDUCIAL_KEYS
            }
            if offset_samples > 0:
                rng = offset_rng(self.seed, record_id, canonical)
                lead_lists = apply_fiducial_offsets(
                    lead_lists,
                    offset_samples=offset_samples,
                    rng=rng,
                    n_samples=max(n_full, n_window + window_start),
                )
            windowed = window_fiducials(
                lead_lists,
                window_start=window_start,
                n_window=n_window,
            )
            q_peaks, s_peaks = derive_q_s_peaks(
                np.asarray(series),
                windowed["R_onsets"],
                windowed["R_peaks"],
                windowed["R_offsets"],
            )
            packed = _empty_lead()
            for key, values in windowed.items():
                packed[key] = np.asarray(values, dtype=int)
            packed["Q_peaks"] = np.asarray(q_peaks, dtype=int)
            packed["S_peaks"] = np.asarray(s_peaks, dtype=int)
            features[lead] = packed
        return features

    def get_ecg_parameters(
        self, signal: Signal
    ) -> Tuple[Signal, Dict[str, Dict[str, np.ndarray]], set[str]]:
        ref, label, window_start = resolve_ludb_record(signal)
        n_full = ref.n_samples
        if n_full <= 0:
            lengths = [int(np.asarray(values).shape[0]) for values in signal["channels"].values()]
            n_full = int(window_start + (max(lengths) if lengths else 0))
        to_clean: Signal = {
            "sampling_rate": int(signal["sampling_rate"]),
            "channels": {lead: np.asarray(values).copy() for lead, values in signal["channels"].items()},
        }
        if signal.get("metadata"):
            to_clean["metadata"] = signal["metadata"]
        clean_signal: Signal = self._clean_signal(to_clean)
        features = self._features_from_label(
            clean_signal,
            label,
            ref.record_id,
            window_start,
            n_full,
        )
        return clean_signal, features, set()

    def delineate(self, signal: Signal) -> Tuple[Signal, List[HeartbeatRecord]]:
        # Resolve before super().delineate so a non-LUDB signal fails clearly
        # instead of returning empty beats after a swallowed T-P error.
        resolve_ludb_record(signal)
        return super().delineate(signal)
