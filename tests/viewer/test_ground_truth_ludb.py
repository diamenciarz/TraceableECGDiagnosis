import csv
import json
from pathlib import Path

import numpy as np
import pytest

from delineation.delineation_models.GroundTruthLudb import (
    GroundTruthLudbDelineator,
    HUMAN_FIDUCIAL_KEYS,
    INTERFACE_KEYS,
)
from delineation.delineation_utils import signal_to_dict
from delineation.signal_utils import load_npy_with_metadata
from ecgpipeline.paths import UPLOADED_LABEL_FILENAME, UPLOADED_SIGNAL_FILENAME
from tests.dataset_paths import committed_record_dir, missing_record_reason, record_signal_id
from evaluation.delineation_experiments import (
    annotated_stretch_from_label,
    diagnosis_node_names,
    score_results,
    seed_mapping_from_graph,
)
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.evaluate_recording import filter_beats_to_sample_range
from symptom_detection.delineation_runtime import (
    _instantiate,
    get_delineator,
    list_available_strategy_names,
)
from symptom_detection.evaluate_recording import signal_from_arrays

def _load_record_1():
    folder = committed_record_dir("ludb", "1")
    if folder is None:
        pytest.skip(missing_record_reason("ludb", "1"))
    npy = folder / UPLOADED_SIGNAL_FILENAME
    matrix, sampling_rate, names = load_npy_with_metadata(npy)
    label = json.loads((folder / UPLOADED_LABEL_FILENAME).read_text(encoding="utf-8"))
    signal = signal_from_arrays(
        matrix,
        sampling_rate,
        names,
        metadata={
            "dataset": "ludb",
            "record_id": "1",
            "signal_id": record_signal_id(folder, "ludb", "1"),
            "window_start_sample": 0,
            "source_path": str(npy),
        },
    )
    return signal, label


def test_strategy_is_listed_and_default_constructible():
    names = list_available_strategy_names()
    assert "GroundTruthLudb" in names
    assert "NeurokitDwt" in names
    assert "neurokit_base" not in names
    delineator = _instantiate("GroundTruthLudb")
    assert delineator.__class__.__name__ == "GroundTruthLudbDelineator"
    assert delineator.offset_ms == 0.0
    cached, name = get_delineator("GroundTruthLudb")
    assert name == "GroundTruthLudb"
    assert cached.__class__.__name__ == "GroundTruthLudbDelineator"


def test_record_1_interface_keys_and_offset_zero_matches_human():
    signal, label = _load_record_1()
    delineator = GroundTruthLudbDelineator(offset_ms=0.0, seed=0)
    _, features, _failed = delineator.get_ecg_parameters(signal)
    human = label["delineation"]
    assert set(features) == set(signal["channels"])
    for lead, lead_features in features.items():
        for key in INTERFACE_KEYS:
            assert key in lead_features, f"{lead}.{key}"
        source = human.get(lead) or {}
        for key in HUMAN_FIDUCIAL_KEYS:
            assert np.array_equal(
                np.asarray(lead_features[key], dtype=int),
                np.asarray(source.get(key) or [], dtype=int),
            ), f"{lead}.{key}"


def _copy_signal(signal):
    payload = {
        "sampling_rate": signal["sampling_rate"],
        "channels": {lead: np.asarray(values).copy() for lead, values in signal["channels"].items()},
    }
    if signal.get("metadata"):
        payload["metadata"] = dict(signal["metadata"])
    return payload


def test_same_seed_identical_different_seed_differs():
    signal, _label = _load_record_1()
    a = GroundTruthLudbDelineator(offset_ms=20.0, seed=7)
    b = GroundTruthLudbDelineator(offset_ms=20.0, seed=7)
    c = GroundTruthLudbDelineator(offset_ms=20.0, seed=8)
    _, fa, _ = a.get_ecg_parameters(_copy_signal(signal))
    _, fb, _ = b.get_ecg_parameters(_copy_signal(signal))
    _, fc, _ = c.get_ecg_parameters(_copy_signal(signal))
    lead = "II"
    for key in HUMAN_FIDUCIAL_KEYS:
        assert np.array_equal(fa[lead][key], fb[lead][key]), key
    differed = any(not np.array_equal(fa[lead][key], fc[lead][key]) for key in HUMAN_FIDUCIAL_KEYS)
    assert differed, "different seeds produced identical human fiducials"


def test_non_ludb_signal_fails_clearly():
    signal = signal_to_dict(np.zeros((12, 500)), [str(i) for i in range(12)], sampling_rate=500)
    delineator = GroundTruthLudbDelineator()
    with pytest.raises(ValueError, match="GroundTruthLudb"):
        delineator.get_ecg_parameters(signal)


def test_window_start_shifts_annotations():
    signal, label = _load_record_1()
    start, end = 1000, 4000
    sliced = {
        "sampling_rate": signal["sampling_rate"],
        "channels": {lead: np.asarray(values)[start:end] for lead, values in signal["channels"].items()},
        "metadata": {
            "dataset": "ludb",
            "record_id": "1",
            "window_start_sample": start,
        },
    }
    _, features, _ = GroundTruthLudbDelineator().get_ecg_parameters(sliced)
    human_ii = np.asarray(label["delineation"]["II"]["R_peaks"], dtype=int)
    expected = human_ii[(human_ii >= start) & (human_ii < end)] - start
    assert np.array_equal(np.asarray(features["II"]["R_peaks"], dtype=int), expected)


def test_score_results_on_synthetic_jsonl_and_mapping(tmp_path):
    mapping = [
        {
            "node_name": "anterior_STEMI",
            "ludb_label": "STEMI: anterior wall",
            "ludb_group": "Ischemia",
            "notes": "",
            "checked": "1",
        },
        {
            "node_name": "sinus_bradycardia_in_MI",
            "ludb_label": "Sinus bradycardia",
            "ludb_group": "Rhythm",
            "notes": "",
            "checked": "",
        },
    ]
    rows = [
        {
            "record_id": "a",
            "condition": "GT",
            "delineator": "GroundTruthLudb",
            "resulting_diagnoses": ["anterior_STEMI"],
            "ludb_diagnoses": [
                {"label": "STEMI: anterior wall", "group": "Ischemia"},
                {"label": "Left ventricular hypertrophy", "group": "Hypertrophies"},
            ],
        },
        {
            "record_id": "b",
            "condition": "GT",
            "delineator": "GroundTruthLudb",
            "resulting_diagnoses": ["anterior_STEMI", "sinus_bradycardia_in_MI"],
            "ludb_diagnoses": [{"label": "Sinus bradycardia", "group": "Rhythm"}],
        },
        {
            "record_id": "a",
            "condition": "NeurokitDwt",
            "delineator": "NeurokitDwt",
            "resulting_diagnoses": [],
            "ludb_diagnoses": [
                {"label": "STEMI: anterior wall", "group": "Ischemia"},
                {"label": "Left ventricular hypertrophy", "group": "Hypertrophies"},
            ],
        },
        {
            "record_id": "b",
            "condition": "NeurokitDwt",
            "delineator": "NeurokitDwt",
            "resulting_diagnoses": ["sinus_bradycardia_in_MI"],
            "ludb_diagnoses": [{"label": "Sinus bradycardia", "group": "Rhythm"}],
        },
    ]
    scores = score_results(rows, mapping)
    assert scores["n_mapping_rows"] == 1
    assert scores["n_mapping_rows_unchecked"] == 1
    assert scores["uncovered_labels"] == ["Left ventricular hypertrophy", "Sinus bradycardia"]
    assert scores["scored_labels"] == ["STEMI: anterior wall"]
    by_name = {item["condition"]: item for item in scores["conditions"]}
    gt = {item["ludb_label"]: item for item in by_name["GT"]["per_label"]}
    # record a: STEMI TP; record b: STEMI FP. Brady mapping is unchecked, so not scored.
    assert gt["STEMI: anterior wall"]["tp"] == 1
    assert gt["STEMI: anterior wall"]["fp"] == 1
    assert gt["STEMI: anterior wall"]["fn"] == 0
    assert "Sinus bradycardia" not in gt
    assert gt["STEMI: anterior wall"]["sensitivity"] == 1.0
    assert gt["STEMI: anterior wall"]["ppv"] == 0.5
    nk = {item["ludb_label"]: item for item in by_name["NeurokitDwt"]["per_label"]}
    assert nk["STEMI: anterior wall"]["fn"] == 1
    assert nk["STEMI: anterior wall"]["tp"] == 0
    assert "Sinus bradycardia" not in nk
    mapping_path = tmp_path / "diagnosis_mapping.csv"
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["node_name", "ludb_label", "ludb_group", "notes", "checked"]
        )
        writer.writeheader()
        writer.writerows(mapping)
    jsonl = tmp_path / "results.jsonl"
    jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    from evaluation.delineation_experiments import score_run

    saved = score_run(tmp_path, mapping_path)
    assert Path(tmp_path / "scores.json").is_file()
    assert saved["uncovered_labels"] == ["Left ventricular hypertrophy", "Sinus bradycardia"]
    assert saved["scored_labels"] == ["STEMI: anterior wall"]


def test_annotated_stretch_record_1():
    _signal, label = _load_record_1()
    span = annotated_stretch_from_label(label)
    assert span is not None
    start, end = span
    assert start == 633
    assert end == 4003
    lead_ii = annotated_stretch_from_label(label, lead="II")
    assert lead_ii is not None
    assert start <= lead_ii[0] < lead_ii[1] <= end


def test_filter_beats_to_annotated_stretch():
    start, end = 100, 500
    inside = HeartbeatRecord(0, BeatBoundary(200, 300), leads={"II": {"R_peaks": 250}})
    outside = HeartbeatRecord(1, BeatBoundary(0, 80), leads={"II": {"R_peaks": 40}})
    r_in_span = HeartbeatRecord(2, BeatBoundary(480, 600), leads={"II": {"R_peaks": 499}})
    r_outside_other_in = HeartbeatRecord(
        3, BeatBoundary(50, 150), leads={"II": {"R_peaks": 60, "T_peaks": 120}}
    )
    no_r_fiducial_in = HeartbeatRecord(4, BeatBoundary(200, 280), leads={"II": {"T_peaks": 240}})
    kept = filter_beats_to_sample_range(
        [inside, outside, r_in_span, r_outside_other_in, no_r_fiducial_in], start, end
    )
    r_or_t = []
    for beat in kept:
        feats = beat.leads["II"]
        r_or_t.append(feats.get("R_peaks", feats.get("T_peaks")))
    assert r_or_t == [250, 499, 240]
    assert [beat.beat_id for beat in kept] == [0, 1, 2]


def test_seed_mapping_from_diagnosis_nodes(tmp_path):
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_node("zzz_dx", type="Diagnosis")
    graph.add_node("heart_rate", type="ECG")
    graph.add_node("aaa_dx", type="Diagnosis", Name="AAA")
    path = tmp_path / "diagnosis_mapping.csv"
    seed_mapping_from_graph(path, graph)
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["node_name"] for row in rows] == ["aaa_dx", "zzz_dx"]
    assert all(row["ludb_label"] == "" for row in rows)
    assert all(row["checked"] == "0" for row in rows)
    assert diagnosis_node_names(graph) == ["aaa_dx", "zzz_dx"]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["node_name", "ludb_label", "ludb_group", "notes", "checked"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "node_name": "aaa_dx",
                "ludb_label": "STEMI: anterior wall",
                "ludb_group": "Ischemia",
                "notes": "keep me",
                "checked": "1",
            }
        )
    seed_mapping_from_graph(path, graph)
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_name = {row["node_name"]: row for row in rows}
    assert by_name["aaa_dx"]["ludb_label"] == "STEMI: anterior wall"
    assert by_name["aaa_dx"]["checked"] == "1"
    assert by_name["zzz_dx"]["ludb_label"] == ""
    assert by_name["zzz_dx"]["checked"] == "0"
