"""STAFF III evaluation reads ground truth only from label.json ``ground_truth``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation import common as C
from evaluation import staff_eval as E

FS = 100
N_SAMPLES = 1000

GROUND_TRUTH = {
    "events": [
        {"id": "e0", "label": "balloon inflation", "sample": 200},
        {"id": "e1", "label": "balloon deflation", "sample": 400},
        {"id": "e2", "label": "balloon inflation", "sample": 600},
        {"id": "e3", "label": "balloon deflation", "sample": 800},
    ],
    "regions": [
        {"id": "r0", "label": "BI1 balloon inflation", "start_sample": 200, "end_sample": 400},
    ],
    "territories": [
        {"id": "t0", "artery": "RCA", "label": "RCA", "start_sample": 200, "end_sample": 400},
    ],
}


def _staff_label(**extra) -> dict:
    label = {
        "dataset": "staff_iii",
        "record_id": "900a",
        "fs": FS,
        "n_samples": N_SAMPLES,
        "channels": ["I", "II"],
        "subject": {},
        "diagnoses": [],
        "delineation": {},
        "ground_truth": json.loads(json.dumps(GROUND_TRUTH)),
    }
    label.update(extra)
    return label


def test_staff_reads_artery_phase_and_inflations_from_ground_truth():
    labels = _staff_label()
    assert E.record_artery(labels) == "RCA"
    assert E._phase_from_labels(labels) == "inflation"
    assert E.balloon_up_intervals(labels) == [(200, 400), (600, 800)]
    assert "RCA" in C.format_staff_title("900a", labels)


def test_staff_phase_uses_events_when_regions_are_missing():
    labels = _staff_label()
    del labels["ground_truth"]["regions"]
    assert E._phase_from_labels(labels) == "inflation"


def test_staff_ignores_top_level_ground_truth_keys():
    labels = _staff_label(
        events=GROUND_TRUTH["events"],
        regions=GROUND_TRUTH["regions"],
        territories=GROUND_TRUTH["territories"],
        occluded_artery="LAD",
        phase="inflation",
    )
    del labels["ground_truth"]
    assert E.record_artery(labels) is None
    assert E._phase_from_labels(labels) == "baseline"
    assert E.balloon_up_intervals(labels) == []
    assert C.format_staff_title("900a", labels) == "STAFF III 900a · 10 s"


def test_staff_load_index_and_plot_read_ground_truth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    datasets = tmp_path / "datasets"
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", datasets)
    processed = tmp_path / "processed" / "staff_iii"
    processed.mkdir(parents=True)
    folder = datasets / "staff_iii" / "records" / "900a"
    folder.mkdir(parents=True)
    (folder / C.UPLOADED_LABEL_FILENAME).write_text(json.dumps(_staff_label()), encoding="utf-8")
    np.save(folder / C.UPLOADED_SIGNAL_FILENAME, np.zeros((2, N_SAMPLES), dtype=np.float32))

    index = C.load_index(processed)
    assert index.loc[0, "occluded_artery"] == "RCA"

    fig = C.plot_staff_record("900a", processed, show=False)
    assert "RCA" in fig.layout.title.text
    shapes = [shape for shape in fig.layout.shapes or () if shape.x0 is not None]
    assert shapes, "inflation segments from ground_truth.events should be painted"


def test_load_index_ignores_old_top_level_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    datasets = tmp_path / "datasets"
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", datasets)
    processed = tmp_path / "processed" / "staff_iii"
    processed.mkdir(parents=True)
    folder = datasets / "staff_iii" / "records" / "900a"
    folder.mkdir(parents=True)
    label = _staff_label(
        patient_id="old-patient",
        phase="inflation",
        age=99,
        sex="male",
        is_norm=True,
        duration_s=123,
    )
    label["ground_truth"]["patient_id"] = "gt-patient"
    label["ground_truth"]["phase"] = "baseline"
    label["ground_truth"]["is_norm"] = False
    (folder / C.UPLOADED_LABEL_FILENAME).write_text(json.dumps(label), encoding="utf-8")
    (folder / C.UPLOADED_CONTEXT_FILENAME).write_text("age: 70\nsex: female\n", encoding="utf-8")

    index = C.load_index(processed)
    row = index.loc[0]
    assert row["record_id"] == "900a"
    assert row["fs"] == FS
    assert row["n_samples"] == N_SAMPLES
    assert "duration_s" not in index.columns
    assert row["patient_id"] == "gt-patient"
    assert row["phase"] == "baseline"
    assert bool(row["is_norm"]) is False
    assert "age" not in index.columns
    assert "sex" not in index.columns
