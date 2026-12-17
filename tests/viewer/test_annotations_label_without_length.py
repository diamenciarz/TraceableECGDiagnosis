"""Uploaded recordings whose label.json has only fs and channels still get annotation bounds (length from signal.npy)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.annotations import _bounds_from_label


def test_length_comes_from_npy_header_when_label_has_none(tmp_path: Path) -> None:
    label = tmp_path / "label.json"
    label.write_text(json.dumps({"fs": 500, "channels": ["I", "II"]}), encoding="utf-8")
    npy = tmp_path / "signal.npy"
    np.save(npy, np.zeros((2, 1234), dtype=np.float32))
    assert _bounds_from_label(label, npy) == {"fs": 500.0, "n_samples": 1234, "channels": ["I", "II"]}


def test_demo_patient_e_label_is_readable() -> None:
    root = Path(__file__).resolve().parents[2] / "data/demo/E/uploaded/Demo_patient_E/ecg_2026-11-02_1144"
    bounds = _bounds_from_label(root / "label.json", root / "signal.npy")
    assert bounds["n_samples"] > 0 and len(bounds["channels"]) == 12
