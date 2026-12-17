#!/usr/bin/env python3
"""Time full rule evaluation on one recording, including ECG scripts.

No graph under data/ currently ships ecg_features/*.py. This harness loads a
real GraphML run and a LUDB recording, then attaches a few representative
scripts so the number includes script execution (in-process before the
sandbox, isolated after).
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from delineation.signal_utils import load_npy_with_metadata
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.evaluate_recording import evaluate_recording, signal_from_arrays

GRAPH = (
    REPO
    / "data"
    / "graph_building"
    / "runs"
    / "run_20261011_211839_222-nodes_single-tools"
    / "Graph.graphml"
)
from ecgpipeline.paths import DATASETS_ROOT, UPLOADED_SIGNAL_FILENAME

RECORDING = DATASETS_ROOT / "ludb" / "records" / "10" / UPLOADED_SIGNAL_FILENAME

BEAT_SCRIPT = """\
def compute(ecg):
    import numpy as np
    found = {}
    for beat in ecg.beats:
        lead = beat.fiducials.get("V1") or {}
        if "R_peaks" in lead:
            idx = int(lead["R_peaks"])
            if 0 <= idx < ecg.n_samples:
                found[beat.beat_id] = float(np.abs(ecg.signal[0, idx]))
    return found
"""

RECORDING_SCRIPT = """\
def compute(ecg):
    import numpy as np
    import math
    peaks = []
    for beat in ecg.beats:
        lead = beat.fiducials.get("II") or {}
        if "R_peaks" in lead:
            peaks.append(lead["R_peaks"])
    if len(peaks) < 2:
        return 0.0
    rr = np.diff(np.asarray(peaks, dtype=float))
    return float(60.0 * ecg.sampling_rate / np.median(rr))
"""

SHAPE_SCRIPT = """\
def compute(ecg):
    import numpy as np
    out = {}
    for beat in ecg.beats:
        start = max(0, int(beat.start))
        end = min(int(ecg.n_samples), int(beat.end))
        if end <= start:
            continue
        seg = ecg.signal[1, start:end]
        out[beat.beat_id] = bool(np.max(np.abs(seg)) > 0.1)
    return out
"""


def _attach_scripts(graph, root: Path) -> None:
    folder = root / "ecg_features"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "timing_v1_r.py").write_text(BEAT_SCRIPT, encoding="utf-8")
    (folder / "timing_hr.py").write_text(RECORDING_SCRIPT, encoding="utf-8")
    (folder / "timing_shape.py").write_text(SHAPE_SCRIPT, encoding="utf-8")
    graph.add_node(
        "timing_v1_r",
        type="ECG",
        feature_script="ecg_features/timing_v1_r.py",
        feature_scope="beat",
    )
    graph.add_node(
        "timing_hr",
        type="ECG",
        feature_script="ecg_features/timing_hr.py",
        feature_scope="recording",
    )
    graph.add_node(
        "timing_shape",
        type="ECG",
        feature_script="ecg_features/timing_shape.py",
        feature_scope="beat",
    )
    graph.add_node(
        "timing_script_rule",
        type="Rule",
        formula="timing_v1_r > 0 and timing_hr > 0 and timing_shape",
    )


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def main() -> int:
    if not GRAPH.is_file():
        raise SystemExit(f"missing graph: {GRAPH}")
    if not RECORDING.is_file():
        raise SystemExit(f"missing recording: {RECORDING}")

    samples, fs, channels = load_npy_with_metadata(RECORDING)
    signal = signal_from_arrays(samples, fs, channels)
    repeats = 3

    detector_plain = AnomalyDetector.from_graphml(GRAPH)
    t0 = time.perf_counter()
    first = evaluate_recording(signal, detector=detector_plain, include_trace=True)
    delineate_and_rules_s = time.perf_counter() - t0
    ir = first["ir"]
    cleaned = {name: np.asarray(values) for name, values in first["cleaned"]["channels"].items()}

    plain_times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        detector_plain.evaluate_rules(cleaned, int(fs), ir, include_trace=True)
        plain_times.append(time.perf_counter() - t0)

    tmp = Path(tempfile.mkdtemp(prefix="ecg_script_timing_"))
    try:
        shutil.copy2(GRAPH, tmp / "Graph.graphml")
        detector = AnomalyDetector.from_graphml(tmp / "Graph.graphml")
        _attach_scripts(detector.graph, tmp)
        script_times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            result = detector.evaluate_rules(cleaned, int(fs), ir, include_trace=True)
            script_times.append(time.perf_counter() - t0)
        satisfied = list(result.get("satisfied_rules") or [])
        script_rule_ok = "timing_script_rule" in satisfied
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    payload = {
        "graph": str(GRAPH.relative_to(REPO)),
        "recording": str(RECORDING.relative_to(REPO)),
        "fs": int(fs),
        "n_samples": int(np.asarray(samples).shape[-1]),
        "n_beats": len(getattr(ir, "beats", []) or []),
        "repeats": repeats,
        "delineate_plus_first_evaluate_s": round(delineate_and_rules_s, 4),
        "evaluate_rules_plain_s": [round(x, 4) for x in plain_times],
        "evaluate_rules_plain_median_s": round(_median(plain_times), 4),
        "evaluate_rules_with_scripts_s": [round(x, 4) for x in script_times],
        "evaluate_rules_with_scripts_median_s": round(_median(script_times), 4),
        "timing_script_rule_satisfied": script_rule_ok,
        "n_graph_nodes": int(detector_plain.graph.number_of_nodes()),
    }
    out = REPO / "scripts" / "time_ecg_script_eval_last.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
