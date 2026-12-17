"""ECG script contract: example check, engine alignment, and a failing script."""

from pathlib import Path

import networkx as nx
import numpy as np

from delineation.signal_utils import _STANDARD_12_LEAD_ORDER
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord, build_ir_from_heartbeat_records
from symptom_detection.ecg_scripts import (
    BeatView,
    EcgScriptInputs,
    check_script,
    script_inputs_from_ir,
    NO_SCRIPTS_HASH,
    scripts_hash,
)
from symptom_detection.evaluate_recording import beat_in_sample_range


def _example() -> EcgScriptInputs:
    beats = [
        BeatView(1, 0, 50, {"V1": {"R_peaks": 10}, "II": {"R_peaks": 11}}),
        BeatView(2, 50, 100, {"II": {"R_peaks": 60}}),
    ]
    return EcgScriptInputs(
        np.zeros((12, 100), dtype=np.float64),
        list(_STANDARD_12_LEAD_ORDER),
        250,
        beats,
        50.0,
        {"II": 50.0},
    )


def _write(path: Path, source: str) -> None:
    path.write_text(source, encoding="utf-8")


def test_check_script_accepts_beat_and_recording_and_rejects_bad_shapes(tmp_path: Path):
    ecg = _example()
    beat = tmp_path / "beat.py"
    recording = tmp_path / "recording.py"
    _write(
        beat,
        "def compute(ecg):\n"
        "    found = {}\n"
        "    for beat in ecg.beats:\n"
        "        lead = beat.fiducials.get('V1') or {}\n"
        "        if 'R_peaks' in lead:\n"
        "            found[beat.beat_id] = True\n"
        "    return found\n",
    )
    _write(
        recording,
        "def compute(ecg):\n"
        "    return float(ecg.signal.shape[0] == 12 and ecg.n_samples == 100)\n",
    )
    beat_result = check_script(beat, ecg, "beat")
    assert beat_result.ok
    assert beat_result.datatype is bool
    assert "1 beats" in beat_result.summary
    recording_result = check_script(recording, ecg, "recording")
    assert recording_result.ok
    assert recording_result.datatype is float
    assert "1.0" in recording_result.summary

    _write(tmp_path / "boom.py", "def compute(ecg):\n    raise RuntimeError('nope')\n")
    boom = check_script(tmp_path / "boom.py", ecg, "recording")
    assert not boom.ok
    assert "RuntimeError" in boom.error

    _write(tmp_path / "shape.py", "def compute(ecg):\n    return [1, 2]\n")
    shape = check_script(tmp_path / "shape.py", ecg, "beat")
    assert not shape.ok
    assert "dict" in shape.error

    _write(tmp_path / "missing.py", "x = 1\n")
    missing = check_script(tmp_path / "missing.py", ecg, "recording")
    assert not missing.ok
    assert "compute(ecg)" in missing.error

    _write(tmp_path / "nan.py", "def compute(ecg):\n    return float('nan')\n")
    nan = check_script(tmp_path / "nan.py", ecg, "recording")
    assert not nan.ok
    assert "NaN" in nan.error


def test_scripts_hash_tracks_feature_files(tmp_path: Path):
    assert scripts_hash(tmp_path) == NO_SCRIPTS_HASH
    folder = tmp_path / "ecg_features"
    folder.mkdir()
    assert scripts_hash(tmp_path) == NO_SCRIPTS_HASH
    (folder / "a.py").write_text("def compute(ecg):\n    return 1\n", encoding="utf-8")
    first = scripts_hash(tmp_path)
    assert first
    (folder / "a.py").write_text("def compute(ecg):\n    return 2\n", encoding="utf-8")
    assert scripts_hash(tmp_path) != first


def _recording():
    channels = {name: np.zeros(8, dtype=np.float64) for name in _STANDARD_12_LEAD_ORDER}
    channels["V1"][1] = 0.25
    channels["V1"][5] = -0.5
    beats = [
        HeartbeatRecord(4, BeatBoundary(0, 4), {"V1": {"R_peaks": 1}}),
        HeartbeatRecord(9, BeatBoundary(4, 8), {"V1": {"R_peaks": 5}}),
    ]
    ir = build_ir_from_heartbeat_records(beats, fs=250, lead_names=["V1"], signal_length=8)
    return channels, ir


def test_detector_runs_beat_and_recording_scripts_and_isolates_failures(tmp_path: Path):
    features = tmp_path / "ecg_features"
    features.mkdir()
    (features / "v1_r_mv.py").write_text(
        "def compute(ecg):\n"
        "    out = {}\n"
        "    for beat in ecg.beats:\n"
        "        v1 = beat.fiducials.get('V1') or {}\n"
        "        if 'R_peaks' in v1:\n"
        "            out[beat.beat_id] = float(ecg.signal[0, v1['R_peaks']])\n"
        "    return out\n",
        encoding="utf-8",
    )
    (features / "n_samples.py").write_text(
        "def compute(ecg):\n    return int(ecg.n_samples)\n",
        encoding="utf-8",
    )
    (features / "bad_leaf.py").write_text(
        "def compute(ecg):\n    raise RuntimeError('bad script')\n",
        encoding="utf-8",
    )
    graph = nx.DiGraph()
    graph.add_node(
        "v1_r_mv",
        type="ECG",
        feature_script="ecg_features/v1_r_mv.py",
        feature_scope="beat",
    )
    graph.add_node(
        "n_samples",
        type="ECG",
        feature_script="ecg_features/n_samples.py",
        feature_scope="recording",
    )
    graph.add_node(
        "bad_leaf",
        type="ECG",
        feature_script="ecg_features/bad_leaf.py",
        feature_scope="recording",
    )
    graph.add_node("rule_v1", type="Rule", formula="v1_r_mv > 0")
    graph.add_node("rule_len", type="Rule", formula="n_samples > 0")
    graph.add_node("rule_bad", type="Rule", formula="bad_leaf > 0")
    detector = AnomalyDetector(graph, script_root=tmp_path)
    channels, ir = _recording()
    rules = detector.evaluate_rules(channels, 250, ir, include_trace=True)
    assert "rule_v1" in rules["satisfied_rules"]
    assert "rule_len" in rules["satisfied_rules"]
    assert "rule_bad" not in rules["satisfied_rules"]
    traced = {row["rule_name"]: row for row in rules["trace"]["rules"]}
    assert traced["rule_bad"]["unavailable"] is True

    beat = detector._evaluate_symptom("v1_r_mv", channels, 250, ir, _cache={})
    assert beat.trace["source"] == "script"
    assert beat.trace["available"] is True
    assert beat.trace["feature_scope"] == "beat"
    assert beat.beat_ids.tolist() == [4, 9]
    assert beat.indexes.tolist() == [0, 4]
    assert np.allclose(beat.value, [0.25, -0.5])

    recording = detector._evaluate_symptom("n_samples", channels, 250, ir, _cache={})
    assert recording.value == 8
    assert recording.indexes.size == 0
    assert recording.beat_ids.size == 0
    assert recording.trace["feature_scope"] == "recording"

    bad = detector._evaluate_symptom("bad_leaf", channels, 250, ir, _cache={})
    assert bad.trace["available"] is False
    assert bad.value is None
    assert "RuntimeError" in bad.trace["error"]

    missing = AnomalyDetector(
        nx.DiGraph(graph),
        script_root=None,
    )._evaluate_symptom("n_samples", channels, 250, ir, _cache={})
    assert missing.trace["available"] is False
    assert "Script root" in missing.trace["error"]


def test_script_inputs_skip_non_finite_fiducials():
    """NaN and inf fiducials are omitted. int(NaN) must not crash the script."""
    beat = HeartbeatRecord(
        3,
        BeatBoundary(0, 40),
        {
            "II": {
                "R_peaks": float("nan"),
                "Q_peaks": float("inf"),
                "S_peaks": np.float64(12.9),
                "T_peaks": float("-inf"),
            },
            "III": {"R_peaks": np.float64("nan")},
        },
    )
    ir = build_ir_from_heartbeat_records(
        [beat],
        fs=250,
        lead_names=["II", "III"],
        signal_length=40,
    )
    ecg = script_inputs_from_ir(np.zeros((2, 40), dtype=np.float64), ["II", "III"], 250, ir)
    assert len(ecg.beats) == 1
    assert ecg.beats[0].fiducials["II"] == {"S_peaks": 12}
    assert "R_peaks" not in ecg.beats[0].fiducials["II"]
    assert "Q_peaks" not in ecg.beats[0].fiducials["II"]
    assert "T_peaks" not in ecg.beats[0].fiducials["II"]
    assert ecg.beats[0].fiducials["III"] == {}


def test_beat_in_sample_range_skips_non_finite_fiducials():
    """The recording filter used before the same scripts ignores NaN and inf."""
    inf_r = HeartbeatRecord(
        1,
        BeatBoundary(0, 20),
        {"II": {"R_peaks": float("inf"), "S_peaks": 5, "Q_peaks": float("nan")}},
    )
    assert beat_in_sample_range(inf_r, 0, 10) is True
    inf_s = HeartbeatRecord(
        2,
        BeatBoundary(0, 20),
        {"V1": {"S_peaks": float("-inf"), "T_peaks": np.float64("nan")}},
    )
    assert beat_in_sample_range(inf_s, 0, 10) is False
