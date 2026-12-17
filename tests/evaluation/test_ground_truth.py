from __future__ import annotations

import json
from pathlib import Path

import pytest

from ecgpipeline.content_hash import record_hash, signal_content_hash
from evaluation.ground_truth import GroundTruth, load_ground_truth

CHANNELS = ["I", "II"]


def _write_record(folder: Path, raw: dict, signal: bytes = b"abc", context: str | None = "hello") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "label.json").write_text(json.dumps(raw), encoding="utf-8")
    (folder / "signal.npy").write_bytes(signal)
    if context is not None:
        (folder / "context.txt").write_text(context, encoding="utf-8")
    return folder


def test_ground_truth_direct_construction_raises():
    with pytest.raises(TypeError, match="load_ground_truth"):
        GroundTruth(
            dataset=None,
            record_id=None,
            documents=(),
            diagnoses=(),
            delineation={},
            regions=(),
            events=(),
            territories=(),
            scalars={},
        )


def test_load_ground_truth_round_trip(tmp_path: Path):
    raw = {
        "dataset": "demo",
        "record_id": "rec-1",
        "fs": 500,
        "n_samples": 20,
        "channels": CHANNELS,
        "diagnoses": [{"id": "stemi", "label": "STEMI"}],
        "ground_truth": {"axis": "normal"},
    }
    record_dir = _write_record(tmp_path / "rec-1", raw)
    truth = load_ground_truth(record_dir)
    assert isinstance(truth, GroundTruth)
    assert truth.diagnoses[0]["label"] == "STEMI"
    assert truth.scalars["axis"] == "normal"
    canonical = truth.as_canonical()
    hashed = record_hash(
        signal_content_hash(record_dir / "signal.npy"),
        truth,
        {"age": 40},
        "hello",
    )
    again = record_hash(
        signal_content_hash(record_dir / "signal.npy"),
        canonical,
        {"age": 40},
        "hello",
    )
    assert hashed == again
    assert hashed.startswith("rh1:")
