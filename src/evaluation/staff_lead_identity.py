"""STAFF III limb-lead identity (STA-479): committed remap table + shared gate helpers.

Used by the converter (``evaluation.common.convert_staff_record``), the
investigation script and the tests. Load, reasoning and the signal-check never
import the remap: they read the converted file as stored.

Identity: ``II - (I + III)`` within 0.075 mV (never loosened here). Windows are
``ANALYSIS_WINDOW_SECONDS`` computed from the record's ``fs``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REMAP_TABLE_PATH = Path(__file__).with_name("staff_iii_channel_remap.json")

IDENTITY_TOLERANCE_MV = 0.075
ANALYSIS_WINDOW_SECONDS = 10  # same value as symptom_detection.analysis_window
MIN_FINITE_SECONDS = 1
STAFF_DAT_HEADER_BYTES = 512
STAFF_DAT_BYTES_PER_SAMPLE = 2


class StaffIIIRemapError(ValueError):
    """The remap table or a record's channels cannot be applied."""


class StaffIIILimbIdentityError(ValueError):
    """Every counted 10 s window of a converted record fails I + III = II."""


class StaffIIIDatSizeError(ValueError):
    """Source ``.dat`` size is not 512 + n_samples * channels * 2 for the read used."""


class StaffIIIExcludedRecordError(ValueError):
    """The record is excluded from evaluation (see ``excluded`` in the remap table)."""


def load_remap_table() -> dict[str, Any]:
    """Read the committed table. Not cached: tests swap ``REMAP_TABLE_PATH`` or this function."""
    return json.loads(REMAP_TABLE_PATH.read_text(encoding="utf-8"))


def excluded_record_ids() -> frozenset[str]:
    return frozenset((load_remap_table().get("excluded") or {}).keys())


def check_excluded(record_id: str) -> None:
    excluded = (load_remap_table().get("excluded") or {}).get(str(record_id))
    if excluded is not None:
        raise StaffIIIExcludedRecordError(
            f"STAFF III record {record_id!r} is excluded from evaluation "
            f"({excluded.get('reason')}; keeps {excluded.get('keeps_record')}). "
            f"See {REMAP_TABLE_PATH.name} and {excluded.get('citation')}."
        )


def expected_dat_size(n_samples: int, channels: int) -> int:
    return STAFF_DAT_HEADER_BYTES + int(n_samples) * int(channels) * STAFF_DAT_BYTES_PER_SAMPLE


def check_dat_size(dat_path: Path, n_samples: int, channels: int, record_id: str) -> None:
    """Raise unless ``dat_path`` is exactly 512 + n_samples * channels * 2 bytes."""
    actual = Path(dat_path).stat().st_size
    expected = expected_dat_size(n_samples, channels)
    if actual != expected:
        raise StaffIIIDatSizeError(
            f"{record_id}: {Path(dat_path).name} is {actual} bytes, expected {expected} "
            f"= {STAFF_DAT_HEADER_BYTES} + {n_samples} samples x {channels} channels x "
            f"{STAFF_DAT_BYTES_PER_SAMPLE} for the read used. Header and data disagree."
        )


# ---------------------------------------------------------------------------
# Identity residual and windows (shared with docs/specs/STA-479/analyze_lead_identity.py)
# ---------------------------------------------------------------------------


def finite_mask(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones(np.asarray(arrays[0]).shape[0], dtype=bool)
    for array in arrays:
        mask &= np.isfinite(array)
    return mask


def residual_max_p95(
    lead_i: np.ndarray, lead_ii: np.ndarray, lead_iii: np.ndarray
) -> tuple[float | None, float | None, int, int]:
    """(max, p95, n_finite, n_non_finite) of ``|II - (I + III)|`` on finite samples."""
    mask = finite_mask(lead_i, lead_ii, lead_iii)
    if int(mask.sum()) == 0:
        return None, None, 0, int(len(lead_i))
    residual = np.abs(lead_ii[mask] - (lead_i[mask] + lead_iii[mask]))
    return (
        float(np.max(residual)),
        float(np.percentile(residual, 95)),
        int(mask.sum()),
        int((~mask).sum()),
    )


def window_samples(fs: float, window_seconds: float = ANALYSIS_WINDOW_SECONDS) -> int:
    return int(round(float(window_seconds) * float(fs)))


def window_counts(
    lead_i: np.ndarray,
    lead_ii: np.ndarray,
    lead_iii: np.ndarray,
    fs: float,
    tol: float = IDENTITY_TOLERANCE_MV,
    window_seconds: float = ANALYSIS_WINDOW_SECONDS,
) -> tuple[int, int]:
    """``(fails, counted)`` over non-overlapping windows of ``round(window_seconds * fs)`` samples.

    A window is counted only when it has at least ``round(fs)`` (1 s) finite
    samples. The trailing partial window counts under the same rule. ``fs`` is
    the record's own rate; nothing here assumes 1000 Hz.
    """
    win = window_samples(fs, window_seconds)
    min_finite = int(round(MIN_FINITE_SECONDS * float(fs)))
    if win <= 0:
        return 0, 0
    n = int(lead_i.shape[0])
    bounds = [(i * win, (i + 1) * win) for i in range(n // win)]
    if n % win >= max(min_finite, 1):
        bounds.append((n // win * win, n))
    counted = 0
    fails = 0
    for lo, hi in bounds:
        sl_i, sl_ii, sl_iii = lead_i[lo:hi], lead_ii[lo:hi], lead_iii[lo:hi]
        mask = finite_mask(sl_i, sl_ii, sl_iii)
        if int(mask.sum()) < max(min_finite, 1):
            continue
        counted += 1
        if float(np.max(np.abs(sl_ii[mask] - (sl_i[mask] + sl_iii[mask])))) > tol:
            fails += 1
    return fails, counted


def identity_summary(
    lead_i: np.ndarray,
    lead_ii: np.ndarray,
    lead_iii: np.ndarray,
    fs: float,
    tol: float = IDENTITY_TOLERANCE_MV,
) -> dict[str, Any]:
    peak, p95, _, _ = residual_max_p95(lead_i, lead_ii, lead_iii)
    fails, counted = window_counts(lead_i, lead_ii, lead_iii, fs, tol)
    return {"max_mV": peak, "p95_mV": p95, "fail_windows": fails, "counted_windows": counted}


def check_limb_identity_gate(
    record_id: str,
    lead_i: np.ndarray,
    lead_ii: np.ndarray,
    lead_iii: np.ndarray,
    fs: float,
    *,
    listed: bool,
) -> dict[str, Any]:
    """Raise only when ``counted >= 1`` and every counted window fails. Never remaps.

    Zero counted windows is not a failure. Exact window counts of table records
    are pinned in tests, not here.
    """
    summary = identity_summary(lead_i, lead_ii, lead_iii, fs)
    fails, counted = summary["fail_windows"], summary["counted_windows"]
    if counted >= 1 and fails == counted:
        where = (
            "even after its remap-table entry"
            if listed
            else "and it is not in the remap table (no remap is invented)"
        )
        raise StaffIIILimbIdentityError(
            f"{record_id}: II - (I + III) exceeds {IDENTITY_TOLERANCE_MV} mV on all {counted} "
            f"counted {ANALYSIS_WINDOW_SECONDS} s windows {where}. "
            f"Nothing was written. See docs/specs/STA-479/spec.md."
        )
    return summary


# ---------------------------------------------------------------------------
# Remap
# ---------------------------------------------------------------------------


def relabel_channels(
    channel_names: list[str], table: dict[str, Any], permutation_id: str
) -> list[str]:
    """Header names -> true lead names under one table permutation."""
    permutation = (table.get("permutations") or {}).get(permutation_id)
    if permutation is None:
        raise StaffIIIRemapError(f"remap table has no permutation {permutation_id!r}")
    missing = [name for name in permutation["header_order"] if name not in channel_names]
    if missing:
        raise StaffIIIRemapError(
            f"permutation {permutation_id!r} needs header channels {missing}; record has {channel_names}"
        )
    mapping = permutation["header_name_to_true_lead"]
    return [mapping.get(name, name) for name in channel_names]
