"""STA-409: /api/signal must emit strict JSON when a stored sample is non-finite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ecgpipeline.atomic_io import replace_text, write_atomic
from ecgpipeline.paths import DATASETS_ROOT


def _reject_constant(token: str) -> None:
    raise ValueError(token)


def _write_npy(path: Path, samples: np.ndarray) -> None:
    def write(handle) -> None:
        np.save(handle, samples)

    write_atomic(path, write, binary=True)


def test_api_signal_serializes_non_finite_samples_as_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.signal_sources as sources
    from app.main import app

    record = tmp_path / "tiny" / "records" / "nanwave"
    npy = record / "signal.npy"
    label = record / "label.json"
    samples = np.zeros((2, 6), dtype=np.float64)
    samples[0, 0] = 0.25
    samples[0, 2] = np.nan
    samples[0, 4] = np.inf
    samples[1, 1] = -0.5
    _write_npy(npy, samples)
    replace_text(
        label,
        json.dumps({"fs": 250, "channels": ["III", "II"], "n_samples": 6}) + "\n",
    )
    before_bytes = npy.read_bytes()
    before_mtime = npy.stat().st_mtime_ns
    label_before = label.read_bytes()
    label_mtime = label.stat().st_mtime_ns
    real_record = DATASETS_ROOT / "staff_iii" / "records" / "096c" / "signal.npy"
    real_before = real_record.stat() if real_record.is_file() else None

    monkeypatch.setattr(sources, "DATASETS_ROOT", tmp_path)
    with TestClient(app) as client:
        response = client.get("/api/signal", params={"signal_id": "dataset:tiny/nanwave"})

    assert response.status_code == 200
    body = json.loads(response.text, parse_constant=_reject_constant)
    lead_iii = body["data"]["III"]
    assert lead_iii[0] == 0.25
    assert lead_iii[2] is None
    assert lead_iii[4] is None
    assert body["data"]["II"][1] == -0.5
    assert npy.read_bytes() == before_bytes
    assert npy.stat().st_mtime_ns == before_mtime
    assert label.read_bytes() == label_before
    assert label.stat().st_mtime_ns == label_mtime
    assert tmp_path.resolve() in npy.resolve().parents
    assert DATASETS_ROOT.resolve() not in npy.resolve().parents
    if real_before is not None:
        real_after = real_record.stat()
        assert real_after.st_mtime_ns == real_before.st_mtime_ns
        assert real_after.st_size == real_before.st_size
