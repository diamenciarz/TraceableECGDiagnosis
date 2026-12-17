"""STA-479 test support: synthetic STAFF III WFDB files, pre-remap inversion, median beats.

The raw PhysioNet ``.dat`` files are not in the repo. Pre-remap input is rebuilt
from the committed (converted) recordings by inverting the table permutation and
written as a real WFDB pair (512-byte prefix, ``16+512`` format, gain 1600), so
the production ``convert_staff_record`` runs on genuine files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATASET_RECORDS = REPO / "data" / "datasets" / "staff_iii" / "records"
UPLOADED_ROOT = REPO / "data" / "uploaded" / "staff_iii"
TABLE_PATH = REPO / "src" / "evaluation" / "staff_iii_channel_remap.json"
DUMMY_COLUMN_FIXTURE = Path(__file__).parent / "goldens" / "staff_iii_089e_dummy_column1.json"

HEADER_ORDER = ["V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III"]
GAIN = 1600


def table() -> dict[str, Any]:
    return json.loads(TABLE_PATH.read_text(encoding="utf-8"))


def header_to_true() -> dict[str, str]:
    return dict(table()["permutations"]["limb_first_under_staff_names"]["header_name_to_true_lead"])


def committed_dir(record_id: str) -> Path:
    for root in (DATASET_RECORDS, UPLOADED_ROOT):
        if (root / record_id / "signal.npy").is_file():
            return root / record_id
    raise FileNotFoundError(record_id)


def load_committed(record_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    folder = committed_dir(record_id)
    signal = np.load(folder / "signal.npy")
    label = json.loads((folder / "label.json").read_text(encoding="utf-8"))
    return {name: signal[i] for i, name in enumerate(label["channels"])}, label


def pre_remap_header_channels(record_id: str) -> dict[str, np.ndarray]:
    """Nine header-named channels as the PhysioNet file stores them, from a remapped npy.

    Header name ``h`` carries the true lead ``header_name_to_true_lead[h]``.
    """
    leads, _ = load_committed(record_id)
    return {h: leads[true] for h, true in header_to_true().items()}


def _digital(values: np.ndarray) -> np.ndarray:
    digital = np.full(values.shape, -32768, dtype=np.int64)
    finite = np.isfinite(values)
    digital[finite] = np.rint(values[finite] * GAIN).astype(np.int64)
    return np.clip(digital, -32768, 32767).astype("<i2")


def _header_text(record_id: str, n_columns_declared: int, n_samples: int, fs: int) -> str:
    lines = [f"{record_id} {n_columns_declared} {fs} {n_samples}"]
    lines += [f"{record_id}.dat 16+512 {GAIN} 12 0 0 0 0 {name}" for name in HEADER_ORDER]
    return "\n".join(lines) + "\n"


def write_staff_wfdb(
    stem: Path,
    header_channels: Mapping[str, np.ndarray],
    *,
    fs: int = 1000,
    extra_columns: np.ndarray | None = None,
) -> Path:
    """Write ``stem.hea`` (9 channels, as PhysioNet) and ``stem.dat``.

    ``extra_columns`` (n, k) are prepended as raw int16 columns, giving the
    11-channel 089e layout while the header still says 9.
    """
    record_id = stem.name
    columns = np.stack([_digital(np.asarray(header_channels[name])) for name in HEADER_ORDER], axis=1)
    n_samples = columns.shape[0]
    if extra_columns is not None:
        columns = np.concatenate([extra_columns.astype("<i2"), columns], axis=1)
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".hea").write_text(_header_text(record_id, 9, n_samples, fs), encoding="utf-8")
    with stem.with_suffix(".dat").open("wb") as handle:
        handle.write(b"\0" * 512)
        handle.write(np.ascontiguousarray(columns).tobytes())
    return stem


def dummy_columns_089e(n_samples: int) -> np.ndarray:
    """Columns 0-1 of 089e.dat: 21845 constant and the stepping dummy (recovered prefix)."""
    spec = json.loads(DUMMY_COLUMN_FIXTURE.read_text(encoding="utf-8"))
    col1 = np.where(np.arange(n_samples) % 2 == 0, spec["even"], spec["odd"]).astype(np.int64)
    exceptions = [i for i in spec["exceptions_127_at"] if i < n_samples]
    col1[exceptions] = 127
    col0 = np.full(n_samples, spec["column_0_constant"], dtype=np.int64)
    return np.stack([col0, col1], axis=1)


def write_089e_11ch(stem: Path) -> Path:
    """11-channel 089e.dat rebuilt from the committed converted 089e (header still says 9)."""
    channels = pre_remap_header_channels("089e")
    n = len(next(iter(channels.values())))
    return write_staff_wfdb(stem, channels, extra_columns=dummy_columns_089e(n))


def annotations_for(record_id: str):
    from evaluation import common as C

    frame = C.load_staff_catalogue()
    return frame[frame["record_id"] == record_id]


# ---------------------------------------------------------------------------
# Median-beat comparison (AC7). NeuroKit R peaks on the spatial derivative of the
# nine leads, beats -250..+450 samples around each peak, RMSE on samples 150:450
# (-100..+200 ms at 1 kHz), each median beat mean-removed so a lead's DC level
# (room vs Mason-Likar cath-lab) does not count. First 30 s of each record.
# ---------------------------------------------------------------------------

ALL_LEADS = ["I", "II", "III", "V1", "V2", "V3", "V4", "V5", "V6"]
LIMBS = ["I", "II", "III"]
PRECORDIALS = ["V1", "V2", "V3", "V4", "V5", "V6"]


def _median_beats(leads: Mapping[str, np.ndarray], seconds: int = 30) -> dict[str, np.ndarray]:
    import neurokit2 as nk

    n = seconds * 1000
    data = np.stack([np.nan_to_num(np.asarray(leads[name][:n], dtype=np.float64)) for name in ALL_LEADS])
    derivative = np.sqrt((np.diff(data, axis=1) ** 2).sum(axis=0))
    _, peaks = nk.ecg_peaks(derivative, sampling_rate=1000)
    r = np.asarray(peaks["ECG_R_Peaks"], dtype=int)
    r = r[(r >= 250) & (r + 450 <= data.shape[1])]
    if len(r) < 5:
        raise AssertionError("too few beats for a median beat")
    return {
        name: np.median(np.stack([data[i, p - 250 : p + 450] for p in r]), axis=0)
        for i, name in enumerate(ALL_LEADS)
    }


def _window(beat: np.ndarray) -> np.ndarray:
    segment = beat[150:450]
    return segment - segment.mean()


def median_beat_rmse(
    test_leads: Mapping[str, np.ndarray], reference_leads: Mapping[str, np.ndarray]
) -> dict[str, float]:
    """Per-lead RMSE (mV), same lead name on both sides."""
    test, reference = _median_beats(test_leads), _median_beats(reference_leads)
    return {
        name: float(np.sqrt(np.mean((_window(test[name]) - _window(reference[name])) ** 2)))
        for name in ALL_LEADS
    }


def group_rmse(rmse: Mapping[str, float]) -> dict[str, float]:
    return {
        "limb": float(np.mean([rmse[n] for n in LIMBS])),
        "precordial": float(np.mean([rmse[n] for n in PRECORDIALS])),
    }


def hungarian_precordial_assignment(
    test_leads: Mapping[str, np.ndarray], reference_leads: Mapping[str, np.ndarray]
) -> tuple[list[str], list[float]]:
    """Reference precordial assigned to each test precordial (max correlation) and its r."""
    from scipy.optimize import linear_sum_assignment

    test, reference = _median_beats(test_leads), _median_beats(reference_leads)
    corr = np.array(
        [
            [np.corrcoef(_window(test[a]), _window(reference[b]))[0, 1] for b in PRECORDIALS]
            for a in PRECORDIALS
        ]
    )
    rows, cols = linear_sum_assignment(-corr)
    return [PRECORDIALS[c] for c in cols], [float(corr[r, c]) for r, c in zip(rows, cols)]


def swapped(leads: Mapping[str, np.ndarray], a: str, b: str) -> dict[str, np.ndarray]:
    out = dict(leads)
    out[a], out[b] = leads[b], leads[a]
    return out
