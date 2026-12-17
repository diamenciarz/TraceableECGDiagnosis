"""Eval-script read and write for the shared delineation cache.

The key, identity digest, and on-disk path live in
``symptom_detection.delineation_cache``. These helpers call that store.
They do not re-export it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ecgpipeline.content_hash import signal_content_hash


def _loading_for_npy(npy_path: str | Path) -> str:
    """Fresh ``ld1:`` digest of the label.json beside a recording file."""
    from delineation.signal_utils import companion_metadata_path
    from symptom_detection.delineation_cache import loading_for_label

    return loading_for_label(companion_metadata_path(Path(npy_path)))


def load_entry(
    signal_content: str,
    strategy: str,
    *,
    loading: str,
    cache_dir: Path | None = None,
    ground_truth_block: Any = None,
) -> dict[str, Any] | None:
    """Load a delineation payload by content hash, strategy and loading digest."""
    from symptom_detection.delineation_cache import delineation_key, load_payload

    key = delineation_key(signal_content, strategy, ground_truth_block, loading=loading)
    return load_payload(key, cache_dir=cache_dir)


def save_entry(
    signal_content: str,
    strategy: str,
    payload: dict[str, Any],
    *,
    loading: str,
    cache_dir: Path | None = None,
    signal_id: str = "",
    ground_truth_block: Any = None,
) -> dict[str, Any]:
    """Save a delineation payload under the shared content-hash key."""
    from symptom_detection.delineation_cache import delineation_inputs, delineation_key, save_payload

    inputs = delineation_inputs(signal_content, strategy, ground_truth_block, loading=loading)
    key = delineation_key(signal_content, strategy, ground_truth_block, loading=loading)
    return save_payload(
        key,
        payload,
        cache_dir=cache_dir,
        signal_id=signal_id,
        inputs=inputs,
    )


def load_cached(
    npy_path: str | Path,
    strategy: str,
    *,
    cache_dir: Path | None = None,
    ground_truth_block: Any = None,
) -> dict[str, Any] | None:
    """Load a delineation payload for this signal file and strategy."""
    digest = signal_content_hash(npy_path)
    return load_entry(
        digest,
        strategy,
        loading=_loading_for_npy(npy_path),
        cache_dir=cache_dir,
        ground_truth_block=ground_truth_block,
    )


def save_cached(
    npy_path: str | Path,
    strategy: str,
    payload: dict[str, Any],
    *,
    cache_dir: Path | None = None,
    signal_id: str = "",
    ground_truth_block: Any = None,
) -> dict[str, Any]:
    """Save a delineation payload keyed by this signal file's content hash."""
    digest = signal_content_hash(npy_path)
    return save_entry(
        digest,
        strategy,
        payload,
        loading=_loading_for_npy(npy_path),
        cache_dir=cache_dir,
        signal_id=signal_id,
        ground_truth_block=ground_truth_block,
    )
