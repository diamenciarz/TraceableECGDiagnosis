"""STA-363: LUDB import uses raw digital samples / 1000 (mV), not header gains."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ecgpipeline.paths import UPLOADED_LABEL_FILENAME, UPLOADED_SIGNAL_FILENAME
from tests.dataset_paths import committed_record_dir, missing_record_reason
from evaluation.common import (
    LUDB_SIGNAL_UNITS,
    STANDARD_12_LEADS,
    convert_ludb_record,
    load_processed_record,
    ludb_signal_from_record,
    rewrite_ludb_signal,
)

_EINTHOVEN_ATOL_MV = 1e-6


class _DigitalLudbRecord:
    """WFDB-like record whose digital samples obey Einthoven and are not 1 mV p-p."""

    def __init__(self) -> None:
        n = 16
        lead_i = np.array(
            [0, 100, 200, 400, 200, 0, -80, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            dtype=np.float64,
        )
        lead_iii = np.array(
            [0, 200, 500, 1010, 500, 0, -70, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            dtype=np.float64,
        )
        lead_ii = lead_i + lead_iii
        rest = [np.zeros(n, dtype=np.float64) for _ in range(9)]
        self.d_signal = np.column_stack([lead_i, lead_ii, lead_iii, *rest])
        self.p_signal = None
        self.sig_name = [
            "i",
            "ii",
            "iii",
            "avr",
            "avl",
            "avf",
            "v1",
            "v2",
            "v3",
            "v4",
            "v5",
            "v6",
        ]
        self.fs = 500
        self.sig_len = n
        self.comments = ["<age>: 60", "<sex>: M"]


def _assert_einthoven(signal: np.ndarray, channels: list[str], atol: float = _EINTHOVEN_ATOL_MV) -> None:
    by_name = {name: signal[index] for index, name in enumerate(channels)}
    residual = by_name["II"] - (by_name["I"] + by_name["III"])
    assert float(np.max(np.abs(residual))) <= atol


def _lead_p2p(signal: np.ndarray, channels: list[str], lead: str) -> float:
    return float(np.ptp(signal[channels.index(lead)]))


def test_ludb_digital_samples_convert_to_mv_and_keep_einthoven() -> None:
    signal, channels = ludb_signal_from_record(_DigitalLudbRecord())
    assert channels == STANDARD_12_LEADS
    _assert_einthoven(signal, channels)
    lead_ii = _lead_p2p(signal, channels, "II")
    assert lead_ii == pytest.approx(1.56)
    assert lead_ii != pytest.approx(1.0)
    assert LUDB_SIGNAL_UNITS == "mV"


def test_convert_ludb_record_reads_digital_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", datasets)

    calls: list[bool] = []

    def fake_rdrecord(_path: str, physical: bool = True) -> _DigitalLudbRecord:
        calls.append(physical)
        return _DigitalLudbRecord()

    monkeypatch.setattr("evaluation.common.wfdb.rdrecord", fake_rdrecord)
    monkeypatch.setattr("evaluation.common.load_ludb_delineation", lambda _stem: {})

    row = convert_ludb_record(tmp_path / "1", tmp_path / "processed" / "ludb", "1")
    assert calls == [False]
    assert row["units"] == "mV"

    signal, meta, labels = load_processed_record(tmp_path / "processed" / "ludb", "1")
    assert meta["units"] == "mV"
    assert labels["units"] == "mV"
    _assert_einthoven(signal, list(meta["channels"]))
    assert _lead_p2p(signal, list(meta["channels"]), "II") != pytest.approx(1.0)


def test_rewrite_ludb_signal_leaves_label_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets = tmp_path / "datasets"
    folder = datasets / "ludb" / "records" / "7"
    folder.mkdir(parents=True)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", datasets)

    label = {
        "dataset": "ludb",
        "record_id": "7",
        "fs": 500,
        "n_samples": 16,
        "channels": STANDARD_12_LEADS,
        "diagnoses": [{"id": "keep", "label": "keep-me"}],
        "delineation": {"II": {"R_peaks": [3]}},
    }
    label_path = folder / UPLOADED_LABEL_FILENAME
    label_path.write_text(json.dumps(label, indent=2) + "\n", encoding="utf-8")
    np.save(folder / UPLOADED_SIGNAL_FILENAME, np.ones((12, 16)))
    before = label_path.read_bytes()

    monkeypatch.setattr(
        "evaluation.common.wfdb.rdrecord",
        lambda _path, physical=True: _DigitalLudbRecord(),
    )
    rewrite_ludb_signal(tmp_path / "7", tmp_path / "processed" / "ludb", "7")

    assert label_path.read_bytes() == before
    signal = np.load(folder / UPLOADED_SIGNAL_FILENAME)
    _assert_einthoven(signal, STANDARD_12_LEADS)
    assert _lead_p2p(signal, STANDARD_12_LEADS, "II") != pytest.approx(1.0)


def test_committed_record_dir_prefers_datasets_then_uploaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tests.dataset_paths as record_paths

    datasets = tmp_path / "datasets"
    uploaded = tmp_path / "uploaded"
    new = datasets / "ludb" / "records" / "1"
    old = uploaded / "ludb" / "1"
    for folder in (new, old):
        folder.mkdir(parents=True)
        (folder / UPLOADED_SIGNAL_FILENAME).write_bytes(b"npy")
        (folder / UPLOADED_LABEL_FILENAME).write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(record_paths, "DATASETS_ROOT", datasets)
    monkeypatch.setattr(record_paths, "UPLOADED_ROOT", uploaded)
    assert record_paths.committed_record_dir("ludb", "1") == new
    (new / UPLOADED_SIGNAL_FILENAME).unlink()
    assert record_paths.committed_record_dir("ludb", "1") == old
    (old / UPLOADED_LABEL_FILENAME).unlink()
    assert record_paths.committed_record_dir("ludb", "1") is None
    reason = record_paths.missing_record_reason("ludb", "1")
    assert str(new) in reason
    assert str(old) in reason


def test_committed_ludb_record_uses_true_mv_scale() -> None:
    folder = committed_record_dir("ludb", "1")
    if folder is None:
        pytest.skip(missing_record_reason("ludb", "1"))
    signal = np.load(folder / UPLOADED_SIGNAL_FILENAME)
    labels = json.loads((folder / UPLOADED_LABEL_FILENAME).read_text(encoding="utf-8"))
    channels = [str(name) for name in labels["channels"]]
    units = str(labels.get("units") or labels.get("unit") or LUDB_SIGNAL_UNITS)
    assert units == "mV"
    _assert_einthoven(signal, channels)
    assert _lead_p2p(signal, channels, "II") != pytest.approx(1.0)
    assert str(labels.get("record_id") or folder.name) == "1"
