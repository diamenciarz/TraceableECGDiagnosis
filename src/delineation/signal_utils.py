from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Dict, List, Tuple

from ecgpipeline.paths import (
    DEFAULT_SIGNAL_NAME,
    UPLOADED_LABEL_FILENAME,
    UPLOADED_SIGNAL_FILENAME,
)

_STANDARD_12_LEAD_ORDER = [
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
]


def load_signal_metadata(metadata_path: Path) -> Tuple[int, List[str]]:
    """
    Load sampling rate and channel names from a companion ``.json``.

    Expected payload shape:
        {"fs": 500, "channels": ["I", "II", ...]}
    """
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing signal metadata file '{metadata_path}'")

    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Failed to read signal metadata '{metadata_path.name}': {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Signal metadata '{metadata_path.name}' must be a mapping, got {type(data).__name__}"
        )
    if "fs" not in data:
        raise ValueError(f"Signal metadata '{metadata_path.name}' is missing 'fs'")
    if "channels" not in data:
        raise ValueError(f"Signal metadata '{metadata_path.name}' is missing 'channels'")
    try:
        sampling_rate = int(data["fs"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Signal metadata '{metadata_path.name}' has invalid 'fs': {data['fs']!r}"
        ) from exc
    if sampling_rate <= 0:
        raise ValueError(
            f"Signal metadata '{metadata_path.name}' has non-positive 'fs': {sampling_rate}"
        )
    raw_channels = data["channels"]
    if not isinstance(raw_channels, (list, tuple)) or not raw_channels:
        raise ValueError(
            f"Signal metadata '{metadata_path.name}' has invalid 'channels': {raw_channels!r}"
        )
    channel_names = [str(name) for name in raw_channels]
    if any(not name for name in channel_names):
        raise ValueError(
            f"Signal metadata '{metadata_path.name}' contains empty channel names"
        )
    return sampling_rate, channel_names


def signal_loading_fields(label_path: Path) -> dict[str, Any] | None:
    """How the recording is read: ``{"fs": int, "lead_order": [channel, ...]}``.

    Read fresh from ``label.json`` (open, read, close; no memo). ``channels`` is
    kept as written, with no 12-lead padding. A missing, unreadable or
    incomplete label is ``None``.
    """
    try:
        raw = json.loads(Path(label_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    channels = raw.get("channels")
    if "fs" not in raw or not isinstance(channels, (list, tuple)):
        return None
    try:
        fs = int(float(raw["fs"]))
    except (TypeError, ValueError, OverflowError):
        return None
    return {"fs": fs, "lead_order": [str(item) for item in channels]}


def companion_metadata_path(signal_path: Path) -> Path:
    """Recording folder layout: sibling ``label.json`` next to ``signal.npy``."""
    return Path(signal_path).parent / UPLOADED_LABEL_FILENAME


def load_npy_with_metadata(signal_path: Path) -> Tuple[np.ndarray, int, List[str]]:
    """
    Load an ECG ``.npy`` matrix together with its same-stem JSON metadata.

    Returns:
        signal: Raw numpy array as stored on disk.
        sampling_rate: Sampling rate from metadata ``fs``.
        channel_names: Channel names from metadata ``channels``.
    """
    import numpy as np

    metadata_path = companion_metadata_path(signal_path)
    sampling_rate, channel_names = load_signal_metadata(metadata_path)
    signal = np.load(signal_path, allow_pickle=False)
    signal, channel_names = ensure_12_leads(signal, channel_names)
    return signal, sampling_rate, channel_names


def _default_record_dir() -> Path:
    """Published ``ptb_xl/records/00400_hr`` first, then the uploaded copy.

    Roots are read from ``ecgpipeline.paths`` at call time. A from-import would
    keep the path bound when this module was first imported.
    """
    from ecgpipeline import paths as pathmod

    dataset, name = Path(DEFAULT_SIGNAL_NAME).parts
    migrated = pathmod.DATASETS_ROOT / dataset / "records" / name
    if (migrated / pathmod.UPLOADED_SIGNAL_FILENAME).is_file():
        return migrated
    return pathmod.UPLOADED_ROOT / dataset / name


def load_default_signal() -> Tuple[np.ndarray, int, List[str]]:
    """
    Load the default ECG from the published record, or the uploaded copy.

    Returns:
        signal: Loaded ECG signal as a numpy array.
        sampling_rate: Sampling rate of the ECG signal.
        channel_names: Channel names for the loaded signal.
    """
    return load_npy_with_metadata(_default_record_dir() / UPLOADED_SIGNAL_FILENAME)


def get_default_signal_sampling_rate() -> int:
    """
    Get the sampling rate of the default ECG signal.

    Returns:
        sampling_rate: Sampling rate of the ECG signal.
    """
    metadata_path = companion_metadata_path(_default_record_dir() / UPLOADED_SIGNAL_FILENAME)
    try:
        sampling_rate, _ = load_signal_metadata(metadata_path)
        return sampling_rate
    except Exception:
        # Settings import must not fail if the default pair is missing/moved.
        return 500


def ensure_12_leads(
    signal: np.ndarray,
    channel_names: List[str] | None = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Ensure the input signal has 12 leads. If it has 9 leads, expand to 12 leads.

    Args:
        signal: Input ECG signal as a numpy array with shape (n_channels, n_samples).
        channel_names: Optional channel names matching ``signal`` row order. When
            omitted, a legacy fixed 9/12-lead order is assumed.

    Returns:
        signal_12ch: (12, n_samples) array with 12 leads.
        channel_names: List of 12 channel names.
    """
    if channel_names is not None:
        if len(channel_names) != signal.shape[0]:
            raise ValueError(
                f"Channel count mismatch: signal has {signal.shape[0]} rows, "
                f"metadata has {len(channel_names)} names"
            )
        return _ensure_12_leads_from_named(signal, channel_names)

    if signal.shape[0] == 9:
        return expand_to_12_leads(signal)
    if signal.shape[0] == 12:
        return signal, list(_STANDARD_12_LEAD_ORDER)
    raise ValueError(f"Expected 9 or 12 channels, got {signal.shape[0]}")


def _ensure_12_leads_from_named(
    signal: np.ndarray,
    channel_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Build a 12-lead matrix using metadata channel names (derive aVR/aVL/aVF if needed)."""
    import numpy as np

    by_name: Dict[str, np.ndarray] = {
        name: np.asarray(signal[index], dtype=float)
        for index, name in enumerate(channel_names)
    }

    has_augmented = all(name in by_name for name in ("aVR", "aVL", "aVF"))
    has_limb = all(name in by_name for name in ("I", "II"))

    if not has_augmented:
        if not has_limb:
            raise ValueError(
                "Cannot derive augmented leads without channels 'I' and 'II' "
                f"(have {sorted(by_name)})"
            )
        I = by_name["I"]
        II = by_name["II"]
        by_name.setdefault("aVR", -(I + II) / 2)
        by_name.setdefault("aVL", I - II / 2)
        by_name.setdefault("aVF", II - I / 2)
        if "III" not in by_name:
            by_name["III"] = II - I

    missing = [name for name in _STANDARD_12_LEAD_ORDER if name not in by_name]
    if missing:
        raise ValueError(f"Signal is missing required leads after expansion: {missing}")

    signal_12ch = np.vstack([by_name[name] for name in _STANDARD_12_LEAD_ORDER])
    return signal_12ch, list(_STANDARD_12_LEAD_ORDER)


def expand_to_12_leads(signal_9ch: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Expand 9-channel ECG (V1-V6, I, II, III) to 12-lead ECG by deriving augmented leads.

    Args:
        signal_9ch: (9, n_samples) array with channels in order [V1, V2, V3, V4, V5, V6, I, II, III]

    Returns:
        signal_12ch: (12, n_samples) array with leads [V1, V2, V3, V4, V5, V6, I, II, III, aVR, aVL, aVF]
        new_channel_names: List of 12 channel names
    """
    if signal_9ch.shape[0] != 9:
        raise ValueError(f"Expected 9 channels, got {signal_9ch.shape[0]}")

    legacy_names = [
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
        "I",
        "II",
        "III",
    ]
    return _ensure_12_leads_from_named(signal_9ch, legacy_names)
