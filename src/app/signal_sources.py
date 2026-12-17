"""Patient and dataset signal sources, and the ``source_for`` registry (HTTP layer)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from delineation.signal_utils import ensure_12_leads, load_npy_with_metadata
from ecgpipeline.content_hash import signal_content_hash
from ecgpipeline.paths import DATASETS_ROOT
from ecgpipeline.signal_ids import SignalId, parse_signal_id
from ecgpipeline.signal_source import UNKNOWN, LoadedSignal, SignalContext
from evaluation.datasets import DatasetSignalSource, DatasetStore


def _live_content_identity(label_path: Path) -> str:
    """Stable ``live1:`` id written into a live session label. Empty for other recordings."""
    try:
        raw = json.loads(Path(label_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return ""
    if not isinstance(raw, dict):
        return ""
    identity = str(raw.get("content_identity") or "").strip()
    if identity.startswith("live1:"):
        return identity
    return ""


def as_signal_id(value: str | SignalId) -> SignalId:
    if isinstance(value, SignalId):
        return value
    return parse_signal_id(value)


def source_for(
    sid: str | SignalId,
    *,
    signal_root: Path | None = None,
    uploaded_root: Path | None = None,
    datasets_root: Path | None = None,
) -> PatientSignalSource | DatasetSignalSource:
    """Return the source for ``uploaded``/``builtin`` (patients) or ``dataset``."""
    parsed = as_signal_id(sid)
    if parsed.kind == "dataset":
        return DatasetSignalSource(DatasetStore(datasets_root or DATASETS_ROOT))
    if signal_root is None or uploaded_root is None:
        from app.config import settings

        signal_root = signal_root or settings.signal_root_resolved
        uploaded_root = uploaded_root or settings.uploaded_signal_root_resolved
    return PatientSignalSource(signal_root, uploaded_root)


class PatientSignalSource:
    """``uploaded:<patient>/<record>`` (and ``builtin``) recordings in the app registry."""

    kind = "uploaded"

    def __init__(self, signal_root: Path, uploaded_root: Path) -> None:
        self.signal_root = Path(signal_root)
        self.uploaded_root = Path(uploaded_root)

    def npy_path(self, sid: SignalId) -> Path:
        return self._record(sid).npy_path

    def label_path(self, sid: SignalId) -> Path:
        return self._record(sid).json_path

    def load(self, sid: SignalId) -> LoadedSignal:
        record = self._record(sid)
        samples, fs, channels = load_npy_recording(record.npy_path)
        return LoadedSignal(
            samples=samples,
            fs=float(fs),
            channels=tuple(channels),
            n_samples=int(samples.shape[1]) if samples.ndim == 2 else int(samples.shape[0]),
            content_hash=self.content_hash(sid),
        )

    def context(self, sid: SignalId) -> SignalContext:
        from symptom_detection.signal_catalog import context_path

        path = context_path(self.uploaded_root, sid.group, sid.name)
        if not path.is_file():
            return SignalContext(text=UNKNOWN, editable=True)
        text = path.read_text(encoding="utf-8", errors="replace")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        return SignalContext(text=text, editable=True)

    def content_hash(self, sid: SignalId) -> str:
        identity = _live_content_identity(self.label_path(sid))
        if identity:
            return identity
        return signal_content_hash(self.npy_path(sid))

    def _record(self, sid: SignalId) -> Any:
        from symptom_detection.signal_catalog import find_record

        return find_record(str(sid), self.signal_root, self.uploaded_root)


def load_npy_recording(path: Path) -> tuple[Any, int, list[str]]:
    """Load ``.npy`` + companion JSON and normalize to 12 leads (patient pipeline)."""
    try:
        raw, sampling_rate, channel_names = load_npy_with_metadata(path)
        normalized = normalize_signal_shape(raw, expected_channels=len(channel_names))
        signal_12ch, lead_names = ensure_12_leads(normalized, channel_names)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to read signal file '{path.name}': {exc}",
        ) from exc
    return signal_12ch, int(sampling_rate), lead_names


def normalize_signal_shape(
    signal: Any,
    expected_channels: int | None = None,
) -> Any:
    import numpy as np

    arr = np.asarray(signal)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D signal array, got shape {arr.shape}")

    channel_candidates = {9, 12}
    if expected_channels is not None:
        channel_candidates.add(int(expected_channels))

    if arr.shape[0] not in channel_candidates and arr.shape[1] in channel_candidates:
        arr = arr.T

    if expected_channels is not None and arr.shape[0] != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} channels after normalization, got shape {arr.shape}"
        )

    if arr.shape[0] not in channel_candidates:
        raise ValueError(
            f"Expected 9 or 12 channels after normalization, got shape {arr.shape}"
        )

    return arr


def npy_sample_count(path: Path) -> int | None:
    import numpy as np

    try:
        array = np.load(path, mmap_mode="r")
    except Exception:
        return None
    if getattr(array, "ndim", 0) == 1:
        return int(array.shape[0])
    if getattr(array, "ndim", 0) != 2:
        return None
    rows, cols = int(array.shape[0]), int(array.shape[1])
    if rows in {9, 12}:
        return cols
    if cols in {9, 12}:
        return rows
    return max(rows, cols)
