"""STA-364: one beat per QRS anchor, and no_qrs is not scored.

These tests call the delineators' ``delineate`` entry point and the consumers
that turn those beats into rules, windows, pre-close, evaluability and scores.
"""

from __future__ import annotations

from ecgpipeline.content_hash import LOADING_NONE
import json
from pathlib import Path

import numpy as np
import pytest

from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator
from delineation.delineation_models.NeurokitDwt import NeuroKitDwtDelineator
from delineation.delineation_models.neurokit_base import NeuroKitDelineator
from delineation.delineation_models import OpenEcg as openecg_module
from delineation.wave_runs import FRAME_P, FRAME_QRS, FRAME_T
from ecgpipeline.atomic_io import write_pickle_atomic
from ecgpipeline.content_hash import (
    BEAT_POLICY,
    DELINEATION_KEY_PREFIX,
    FIDUCIAL_ORDER_VERSION,
    NO_QRS_STATUS,
    delineation_key_hash,
    short_digest,
)
from ecgpipeline.paths import REPO_ROOT, UPLOADED_LABEL_FILENAME, UPLOADED_ROOT, UPLOADED_SIGNAL_FILENAME
from evaluation.delineation_cache import load_entry
from symptom_detection.delineation_cache import disk_path_for_key
from evaluation.setup import (
    ENGINE_REVISIONS,
    delineation_dependencies,
    mapping_worker_dependencies,
    reasoning_dependencies,
    rules_dependencies,
    stage_key,
)
from symptom_detection.delineation_cache import SignalDelineationCache
from symptom_detection.delineation_selection import artifact_from_cache, cache_from_selection
from symptom_detection.signal_eval import (
    LoadedSignal,
    empty_rules,
    fill_delineation,
    materialize_slots,
    window_delineation_status,
)


def _signal(leads: dict[str, np.ndarray], fs: int = 500) -> dict:
    return {"sampling_rate": fs, "channels": leads}


def _zeros(n: int, *leads: str) -> dict:
    return _signal({lead: np.zeros(n, dtype=float) for lead in leads})


def _array(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _delineate_with_features(features: dict, n: int, leads: tuple[str, ...] = ("II", "V5")):
    signal = _zeros(n, *leads)
    delineator = NeuroKitDelineator()
    delineator.get_ecg_parameters = lambda _signal: (signal, features, set())
    cleaned, beats = delineator.delineate(signal)
    return delineator, cleaned, beats


def test_pless_run_is_one_beat_per_anchor_and_keeps_rr():
    features = {
        "II": {
            "R_peaks": _array([200, 500, 800]),
            "R_onsets": _array([180, 480, 780]),
            "R_offsets": _array([220, 520, 820]),
            "T_offsets": _array([320, 620, 920]),
            "P_onsets": _array([np.nan, np.nan, np.nan]),
            "P_peaks": _array([np.nan, np.nan, np.nan]),
            "P_offsets": _array([np.nan, np.nan, np.nan]),
        },
        "V5": {
            "R_peaks": _array([200, 500, 800]),
            "R_onsets": _array([180, 480, 780]),
            "R_offsets": _array([220, 520, 820]),
            "T_offsets": _array([320, 620, 920]),
            "P_onsets": _array([np.nan, np.nan, np.nan]),
            "P_peaks": _array([np.nan, np.nan, np.nan]),
            "P_offsets": _array([np.nan, np.nan, np.nan]),
        },
    }
    delineator, cleaned, beats = _delineate_with_features(features, 1100)
    assert len(beats) == 3
    assert [beat.beat_id for beat in beats] == [0, 1, 2]
    assert [beat.anchor for beat in beats] == [200, 500, 800]
    assert cleaned["metadata"]["lead_status"] == {"II": "delineated", "V5": "delineated"}
    assert "P_peaks" in cleaned["metadata"]["produced_fiducials"]
    missing = artifact_from_cache(_cache_of(cleaned, beats))["beats"][0]["missing"]["II"]
    assert "P_peaks" in missing
    assert "P_onsets" in missing
    rr = delineator.get_RR_intervals(beats)
    assert list(rr) == [300.0, 300.0]
    span_width = beats[0].boundary.end - beats[0].boundary.start
    assert float(rr[0]) != float(span_width)


def test_odd_gap_uses_bankers_round_and_edges_hit_zero_and_last():
    _, _, odd = _delineate_with_features(
        {
            "II": {"R_peaks": _array([10, 15])},
            "V5": {"R_peaks": _array([10, 15])},
        },
        40,
    )
    assert [(beat.boundary.start, beat.boundary.end) for beat in odd] == [(0, 12), (12, 39)]

    _, _, at_zero = _delineate_with_features(
        {
            "II": {"R_peaks": _array([0, 1])},
            "V5": {"R_peaks": _array([0, 1])},
        },
        6,
    )
    assert [(beat.boundary.start, beat.boundary.end) for beat in at_zero] == [(0, 0), (0, 5)]

    _, _, at_last = _delineate_with_features(
        {
            "II": {"R_peaks": _array([3, 5])},
            "V5": {"R_peaks": _array([3, 5])},
        },
        5,
    )
    assert at_last[0].boundary.end == 4
    assert at_last[-1].boundary.end == 4


def test_t_offset_past_the_cut_stays_on_its_beat_through_window_selection():
    features = {
        "II": {
            "P_onsets": _array([20, 300]),
            "P_peaks": _array([30, 310]),
            "P_offsets": _array([40, 320]),
            "Q_peaks": _array([90, 390]),
            "R_onsets": _array([90, 390]),
            "R_peaks": _array([100, 400]),
            "R_offsets": _array([120, 420]),
            "S_peaks": _array([110, 410]),
            "T_onsets": _array([240, 500]),
            "T_peaks": _array([260, 510]),
            "T_offsets": _array([280, 520]),
        },
        "V5": {
            "P_onsets": _array([20, 210]),
            "P_peaks": _array([28, 220]),
            "P_offsets": _array([36, 230]),
            "Q_peaks": _array([90, 390]),
            "R_onsets": _array([90, 390]),
            "R_peaks": _array([100, 400]),
            "R_offsets": _array([120, 420]),
            "S_peaks": _array([110, 410]),
            "T_onsets": _array([150, 460]),
            "T_peaks": _array([170, 480]),
            "T_offsets": _array([200, 500]),
        },
    }
    delineator, cleaned, beats = _delineate_with_features(features, 600)
    assert len(beats) == 2
    assert beats[0].boundary.end == 250
    assert beats[0].leads["II"]["T_offsets"] == 280
    cache = SignalDelineationCache()
    cache.add_beats(beats, 0, 600)
    cache.absorb_segmentation(cleaned["metadata"])
    owned = cache.select_owned_beats(0, 200, 0, 600)
    assert len(owned) == 1
    assert owned[0].anchor == 100
    assert owned[0].leads["II"]["T_offsets"] == 280
    from symptom_detection.beat_ir import build_ir_from_heartbeat_records

    ir = build_ir_from_heartbeat_records(
        owned,
        fs=500,
        signal_length=600,
        lead_names=["II", "V5"],
        produced_fiducials=cache.produced_fiducials,
        lead_status=cache.lead_status,
        beat_policy=cache.beat_policy,
    )
    assert ir.beats[0].leads["II"]["T_offsets"] == 280
    rr = delineator.get_RR_intervals(beats)
    assert list(rr) == [300.0]
    assert float(rr[0]) != float(beats[0].boundary.end - beats[0].boundary.start)


def test_failed_lead_is_not_listed_as_missing_keys():
    signal = _zeros(800, "II", "V5")
    nan3 = _array([np.nan, np.nan, np.nan])
    r = _array([100, 400, 700])
    features = {
        "II": {
            "R_peaks": r,
            "R_onsets": _array([80, 380, 680]),
            "R_offsets": _array([120, 420, 720]),
            "P_peaks": nan3,
            "P_onsets": nan3,
            "P_offsets": nan3,
            "T_offsets": _array([200, 500, 760]),
        },
        "V5": {
            "R_peaks": r.copy(),
            "P_peaks": _array([]),
        },
    }
    delineator = NeuroKitDelineator()

    def _parameters(_signal):
        return signal, features, {"V5"}

    delineator.get_ecg_parameters = _parameters
    cleaned, beats = delineator.delineate(signal)
    assert cleaned["metadata"]["lead_status"]["II"] == "delineated"
    assert cleaned["metadata"]["lead_status"]["V5"] == "failed"
    artifact = artifact_from_cache(_cache_of(cleaned, beats))
    missing = artifact["beats"][0]["missing"]
    assert "P_peaks" in missing["II"]
    assert "V5" not in missing


def test_ground_truth_keeps_pless_beats_and_counts_extra_p_waves(tmp_path: Path):
    folder = tmp_path / "38"
    folder.mkdir()
    delineation = {}
    for lead, extra_p in (("II", True), ("V5", False)):
        row = {
            "R_onsets": [180, 480, 780],
            "R_peaks": [200, 500, 800],
            "R_offsets": [230, 530, 830],
            "T_onsets": [260],
            "T_peaks": [280],
            "T_offsets": [320],
            "P_onsets": [80, 360, 430] if extra_p else [80],
            "P_peaks": [100, 370, 450] if extra_p else [100],
            "P_offsets": [120, 390, 470] if extra_p else [120],
        }
        delineation[lead] = row
    label = {
        "dataset": "ludb",
        "record_id": "38",
        "n_samples": 1000,
        "channels": ["II", "V5"],
        "delineation": delineation,
    }
    (folder / "label.json").write_text(json.dumps(label), encoding="utf-8")
    signal = _zeros(1000, "II", "V5")
    signal["metadata"] = {
        "dataset": "ludb",
        "record_id": "38",
        "source_path": str(folder),
        "window_start_sample": 0,
    }
    cleaned, beats = GroundTruthLudbDelineator().delineate(signal)
    assert len(beats) == 3
    assert [beat.anchor for beat in beats] == [200, 500, 800]
    assert beats[1].leads["II"]["P_peaks"] == 450
    assert cleaned["metadata"]["fiducial_extras"]["II"]["P_peaks"] == 1
    assert "P_peaks" not in beats[2].leads.get("II", {})


def test_sinus_with_a_tp_pair_in_every_interval_keeps_the_beat_count():
    """Today's T–P rule also yields 3 beats here. The spans move on purpose.

    Old T–P cuts were 350 and 750 (midpoint of T 300/P 400 and T 700/P 800).
    QRS cuts are 400 and 800. The last inclusive end is 1199, not 1199 from a
    different rule: both rules end on the last sample, and the middle cuts differ.
    """
    features = {
        "II": {
            "R_peaks": _array([200, 600, 1000]),
            "R_onsets": _array([180, 580, 980]),
            "R_offsets": _array([220, 620, 1020]),
            "T_offsets": _array([300, 700, 1100]),
            "T_onsets": _array([260, 660, 1060]),
            "T_peaks": _array([280, 680, 1080]),
            "P_onsets": _array([80, 400, 800]),
            "P_peaks": _array([100, 420, 820]),
            "P_offsets": _array([140, 460, 860]),
        }
    }
    signal = _zeros(1200, "II")
    delineator = NeuroKitDelineator()
    delineator.get_ecg_parameters = lambda _signal: (signal, features, set())
    _cleaned, beats = delineator.delineate(signal)
    assert len(beats) == 3
    assert [(beat.boundary.start, beat.boundary.end) for beat in beats] == [
        (0, 400),
        (400, 800),
        (800, 1199),
    ]


def test_no_qrs_is_zero_beats_and_not_scored(monkeypatch: pytest.MonkeyPatch):
    signal = _zeros(5000, "II", "V5")
    empty = _array([])
    features = {
        "II": {"R_peaks": empty, "P_peaks": empty, "T_offsets": empty},
        "V5": {"R_peaks": empty, "P_peaks": empty, "T_offsets": empty},
    }
    delineator = NeuroKitDelineator()
    delineator.get_ecg_parameters = lambda _signal: (signal, features, set())
    cleaned, beats = delineator.delineate(signal)
    assert beats == []
    assert cleaned["metadata"]["delineation_status"] == NO_QRS_STATUS
    assert cleaned["metadata"].get("delineation_status") != "ok"

    loaded = LoadedSignal(
        signal_id="synthetic:no-qrs",
        source_kind="upload",
        label="no-qrs",
        sampling_rate=500,
        lead_names=["II", "V5"],
        signal=signal["channels"],
    )
    cache = SignalDelineationCache(n_samples=5000)
    fill_delineation(
        cache=cache,
        delineator=delineator,
        selected_strategy="NeurokitDwt",
        loaded_signal=loaded,
        full_channels=signal["channels"],
        start=0,
        end=5000,
        n_samples=5000,
        fs=500,
        source_path=None,
        signal_id=loaded.signal_id,
        persist=False,
    )
    assert cache.delineation_status == NO_QRS_STATUS
    assert cache.beats == []
    assert cache.covers_no_qrs(0, 5000)

    scored = {"called": False}

    def _rules(**_kwargs):
        scored["called"] = True
        return empty_rules()

    monkeypatch.setattr("symptom_detection.signal_eval.build_rules_payload", _rules)

    class _Store:
        def lookup(self, _slot):
            return None

        def drop_slot(self, _slot):
            return None

        def store(self, *_args, **_kwargs):
            raise AssertionError("no_qrs was stored as a rule result")

    snaps, _stored, _cached = materialize_slots(
        slot_indexes=[0],
        n_samples=5000,
        fs=500,
        full_channels=signal["channels"],
        cache=cache,
        delineator=delineator,
        loaded_signal=loaded,
        graph_path=Path("unused-graph.graphml"),
        subject=None,
        patient_quote_lookup=None,
        rule_store=_Store(),
        kb_stale=False,
    )
    assert scored["called"] is False
    assert snaps[0]["delineation_status"] == NO_QRS_STATUS
    assert snaps[0]["r_peaks"] == []
    assert window_delineation_status(slot_snaps=snaps, channels=signal["channels"], start=0, end=5000) == NO_QRS_STATUS

    import os
    import subprocess
    import sys

    script = """
import sys
import types
from pathlib import Path
pkg = types.ModuleType("reasoning")
pkg.__path__ = [str(Path("src/reasoning").resolve())]
pkg.__package__ = "reasoning"
sys.modules["reasoning"] = pkg
import networkx as nx
from evaluation.scoring import score_diagnoses
from reasoning.case_builder import build_case_store
from reasoning.preclose import NOTE_NOT_EVALUABLE, STATUS_ABSENT, _decide_candidate
from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS

graph = nx.DiGraph()
graph.add_node("AF", type="Diagnosis")
decision, evidence = _decide_candidate(
    "AF",
    candidate={"rules": ["RuleAF"]},
    graph=graph,
    viz_by_name={"RuleAF": {"satisfied": False, "missing_inputs": []}},
    rule_eval={"RuleAF": {"status": "not_fired", "analysable_beats": 0}},
    available_patient=set(),
    active_qualifiers=[],
    settings={"enabled": True, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}},
    delineation_status="no_qrs",
)
assert decision["status"] != STATUS_ABSENT, decision
assert decision["note"] == NOTE_NOT_EVALUABLE
assert evidence[0]["claim"].startswith("no_qrs")
assert "0 analysable beats" not in evidence[0]["claim"]
case = build_case_store(graph, visualization=[], beats=[], delineation_status="no_qrs")
assert case["evaluability"]["delineation_status"] == "no_qrs"
assert "no_qrs" in case["evaluability"]["case_facts"]
scored = score_diagnoses(
    ["Atrial fibrillation"],
    [],
    {"resulting_diagnoses": [], "diagnosis_ranking": [], "delineation_status": "no_qrs"},
    mode="free",
)
assert scored["verdict"] == "not_evaluable"
assert scored["called"] == []
assert "expected_present" not in scored["checks"]
missing = score_diagnoses(
    ["Atrial fibrillation"],
    [],
    {"delineation_status": DELINEATION_MISSING_STATUS, "diagnosis_ranking": []},
    mode="free",
)
assert missing["verdict"] == "not_evaluable"
print("subprocess-ok")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "subprocess-ok" in proc.stdout


def _base_dc573db_spans(signal_len: int, consensus, features) -> list[tuple[int, int]]:
    """OpenECG spans as they were at dc573db, including the empty-consensus beat."""
    last = max(int(signal_len) - 1, 0)
    if not consensus:
        return [(0, last)] if signal_len else []
    anchors: list[int] = []
    for index, run in enumerate(consensus):
        peaks: list[float] = []
        for feats in features.values():
            r_peaks = np.asarray(feats.get("R_peaks", []), dtype=float).ravel()
            if index < r_peaks.size and np.isfinite(r_peaks[index]):
                peaks.append(float(r_peaks[index]))
        if peaks:
            anchors.append(int(round(float(np.median(peaks)))))
        else:
            anchors.append((int(run[0]) + int(run[1])) // 2)
    cuts = [
        int(round((anchors[index] + anchors[index + 1]) / 2.0))
        for index in range(len(anchors) - 1)
    ]
    return list(zip([0] + cuts, cuts + [last]))


def test_openecg_recorded_frames_match_base_spans(monkeypatch):
    """LUDB 55 and a sinus record, real cleaning, frames recorded once.

    Expected spans are the dc573db formula applied to those frames, not a
    hand-written list. Empty consensus is excluded from that comparison.
    """
    fixture = REPO_ROOT / "tests" / "fixtures" / "sta364_openecg_frames.npz"
    if not fixture.is_file():
        pytest.skip("recorded OpenECG frames were not generated")
    payload = np.load(fixture, allow_pickle=False)
    monkeypatch.setattr(openecg_module, "load_openecg_model", lambda: object())
    from delineation.signal_utils import load_npy_with_metadata
    from symptom_detection.evaluate_recording import signal_from_arrays

    odd_gap = False
    for record_id in ("55", "2"):
        from ecgpipeline.paths import DATASETS_ROOT

        migrated = DATASETS_ROOT / "ludb" / "records" / record_id
        folder = migrated if (migrated / UPLOADED_SIGNAL_FILENAME).is_file() else UPLOADED_ROOT / "ludb" / record_id
        matrix, fs, names = load_npy_with_metadata(folder / UPLOADED_SIGNAL_FILENAME)
        signal = signal_from_arrays(
            matrix,
            fs,
            names,
            metadata={"dataset": "ludb", "record_id": record_id, "window_start_sample": 0},
        )
        leads = [str(name) for name in payload[f"{record_id}_leads"]]
        frames = list(payload[f"{record_id}_frames"])
        assert leads == [str(name) for name in names]
        cursor = {"i": 0}

        def infer(series, fs, model=None, frames=frames, cursor=cursor):
            frame = np.asarray(frames[cursor["i"]], dtype=np.int16)
            cursor["i"] += 1
            assert frame.shape[0] == np.asarray(series).shape[0]
            return frame

        monkeypatch.setattr(openecg_module, "infer_lead_frame", infer)
        delineator = openecg_module.OpenEcgDelineator()
        cleaned, beats = delineator.delineate(signal)
        assert cleaned["metadata"]["beat_policy"] == BEAT_POLICY
        assert "delineation_status" not in cleaned["metadata"]
        cursor["i"] = 0
        clean, features, consensus = delineator.get_ecg_parameters(signal)
        expected = _base_dc573db_spans(
            max(int(np.asarray(v).shape[0]) for v in clean["channels"].values()),
            consensus,
            features,
        )
        assert [(beat.boundary.start, beat.boundary.end) for beat in beats] == expected
        anchors = [int(beat.anchor) for beat in beats]
        odd_gap = odd_gap or any((anchors[i] + anchors[i + 1]) % 2 == 1 for i in range(len(anchors) - 1))
    assert odd_gap, "recorded frames never exercised banker's rounding"

    empty = _zeros(400, "II", "V5")
    monkeypatch.setattr(
        openecg_module,
        "infer_lead_frame",
        lambda series, fs, model=None: np.zeros(np.asarray(series).shape[0], dtype=np.int16),
    )
    empty_cleaned, empty_beats = openecg_module.OpenEcgDelineator().delineate(empty)
    assert empty_beats == []
    assert empty_cleaned["metadata"]["delineation_status"] == NO_QRS_STATUS


def test_beat_policy_misses_old_keys_and_leaves_mapping_alone(tmp_path: Path):
    current = delineation_key_hash("sh1:abc", "NeurokitDwt", loading=LOADING_NONE)
    legacy_body = {
        "signal_content": "sh1:abc",
        "strategy": "NeurokitDwt",
        "fiducial_order": FIDUCIAL_ORDER_VERSION,
    }
    legacy = short_digest(legacy_body, DELINEATION_KEY_PREFIX)
    assert current != legacy
    assert BEAT_POLICY == "qrs-anchor-1"
    from symptom_detection.delineation_cache import CACHE_INPUTS

    assert "beat_policy" in CACHE_INPUTS
    path = disk_path_for_key(legacy, cache_dir=tmp_path)
    write_pickle_atomic(path, {"key": legacy, "beats": [{"beat_id": 0}]})
    assert load_entry("sh1:abc", "NeurokitDwt", loading=LOADING_NONE, cache_dir=tmp_path) is None

    body = delineation_dependencies(
        waveform_digest="wave",
        fs=500,
        lead_order=["II", "V5"],
        units="mV",
        window_policy="full",
        strategy="NeurokitDwt",
        package_version="0",
        adapter_revision=ENGINE_REVISIONS["delineation_adapter"],
    )
    assert ENGINE_REVISIONS["delineation_adapter"] == "beat-ir-2"
    assert body["beat_policy"] == BEAT_POLICY
    assert body["revision"] == "beat-ir-2"
    old = dict(body)
    old["revision"] = "beat-ir-1"
    old.pop("beat_policy", None)
    assert stage_key(body) != stage_key(old)

    rules_new = stage_key(rules_dependencies(
        delineation_output_digest="digest-new",
        mapping_projection_digest="map",
        kb_hash="kb1:abc",
        scripts_hash="scripts",
    ))
    rules_old = stage_key(rules_dependencies(
        delineation_output_digest="digest-old",
        mapping_projection_digest="map",
        kb_hash="kb1:abc",
        scripts_hash="scripts",
    ))
    assert rules_new != rules_old
    reasoning_new = stage_key(reasoning_dependencies(
        rules_output_digest="rules",
        delineation_output_digest="digest-new",
        mapping_context_digest="ctx",
        kb_hash="kb1:abc",
        version="V8",
        model="m",
        config_digest="cfg",
        preclose={"enabled": False},
        document_bundle_digest="docs",
        labels_digest="lb1:test",
    ))
    reasoning_old = stage_key(reasoning_dependencies(
        rules_output_digest="rules",
        delineation_output_digest="digest-old",
        mapping_context_digest="ctx",
        kb_hash="kb1:abc",
        version="V8",
        model="m",
        config_digest="cfg",
        preclose={"enabled": False},
        document_bundle_digest="docs",
        labels_digest="lb1:test",
    ))
    assert reasoning_new != reasoning_old
    mapping = mapping_worker_dependencies(
        document_fingerprints=[{"id": "d1"}],
        node_projection_digest="nodes",
        version="V1",
        model="m",
        config_digest="cfg",
    )
    assert "beat_policy" not in mapping
    assert stage_key(mapping) == stage_key(dict(mapping))


def test_deleted_tp_helpers_have_no_caller():
    banned = (
        "_score_TP_quality",
        "_select_best_ECG_features",
        "_build_lead_TP_pairs",
        "_get_boundary_indexes",
        "_r_peak_midpoint_boundaries",
        "_calculate_heartbeat_boundaries",
        "_build_heartbeats",
        "ecg_features_to_heartbeat_list",
        "compute_beat_boundaries",
    )
    banned = banned + ("_heartbeat_spans_from_consensus",)
    roots = [REPO_ROOT / "src", REPO_ROOT / "docs", REPO_ROOT / "scripts"]
    offenders: list[str] = []
    this_file = Path(__file__).resolve()
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.resolve() == this_file or path.suffix.lower() not in {".py", ".md", ".ipynb"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for name in banned:
                if name in text:
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{name}")
    assert offenders == []


def test_r_search_range_comment_says_samples_and_value_stays_20():
    text = (REPO_ROOT / "src/delineation/delineation_models/neurokit_base.py").read_text(encoding="utf-8")
    matched = [line for line in text.splitlines() if "R_SEARCH_RANGE: int = 20" in line]
    assert len(matched) == 1
    assert "sample" in matched[0].lower()
    assert "ms" not in matched[0].lower()
    assert NeuroKitDelineator().R_SEARCH_RANGE == 20
    doc = (REPO_ROOT / "src/delineation/delineation_models/NEUROKIT_BASE.md").read_text(encoding="utf-8")
    assert "20 samples, not milliseconds" in doc
    assert "R_SEARCH_RANGE` is 20 samples" in doc


def test_ludb_38_anchors_match_expert_lead_ii_qrs():
    from evaluation.beat_coverage import beat_coverage

    from tests.dataset_paths import committed_record_dir, missing_record_reason, record_signal_id

    folder = committed_record_dir("ludb", "38")
    if folder is None:
        pytest.skip(missing_record_reason("ludb", "38"))
    npy = folder / UPLOADED_SIGNAL_FILENAME
    label_path = folder / UPLOADED_LABEL_FILENAME
    from delineation.signal_utils import load_npy_with_metadata
    from symptom_detection.evaluate_recording import signal_from_arrays

    label = json.loads(label_path.read_text(encoding="utf-8"))
    matrix, fs, names = load_npy_with_metadata(npy)
    signal = signal_from_arrays(
        matrix,
        fs,
        names,
        metadata={
            "dataset": "ludb",
            "record_id": "38",
            "signal_id": record_signal_id(folder, "ludb", "38"),
            "window_start_sample": 0,
            "source_path": str(npy),
        },
    )
    expert = label["delineation"]["II"]
    intervals = list(zip(expert["R_onsets"], expert["R_offsets"]))
    assert len(intervals) == len(expert["R_peaks"]) == 15

    for delineator in (NeuroKitDwtDelineator(), GroundTruthLudbDelineator()):
        cleaned, beats = delineator.delineate(signal)
        anchors = [beat.anchor for beat in beats]
        assert all(anchor is not None for anchor in anchors)
        assert len(beats) == len(anchors)
        for onset, offset in intervals:
            hits = [anchor for anchor in anchors if onset <= int(anchor) <= offset]
            assert hits, f"{type(delineator).__name__} missed expert QRS {(onset, offset)}"
            assert len(hits) == 1
        rr = delineator.get_RR_intervals(beats)
        assert list(rr) == [float(anchors[i + 1] - anchors[i]) for i in range(len(anchors) - 1)]
        coverage = beat_coverage(beats, label)
        assert coverage["missed"] == 0
        assert coverage["kept"] == 15
        assert coverage["split"] == 0
        assert coverage["spurious"] == 0
        name = type(delineator).__name__
        if name == "GroundTruthLudbDelineator":
            assert len(beats) == 15
            assert coverage["inside"] == 15
            assert coverage["outside_annotated"] == 0
        else:
            # The splitter keeps the two edge QRS. Coverage counts them outside
            # the annotated stretch, not as spurious.
            assert len(beats) == 17
            assert coverage["inside"] == 15
            assert coverage["outside_annotated"] == 2
        assert cleaned["metadata"]["beat_policy"] == BEAT_POLICY
        assert "delineation_status" not in cleaned["metadata"]


def test_round_trip_of_anchor_does_not_invent_a_missing_list():
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.delineation_selection import canonical_beat

    beat = HeartbeatRecord(beat_id=0, boundary=BeatBoundary(0, 10), leads={"II": {"R_peaks": 4}})
    row = canonical_beat(beat)
    assert row["anchor"] is None
    assert "missing" not in row
    restored = cache_from_selection({"beats": [row], "coverage": []})
    assert restored.beats[0].anchor is None


def test_ground_truth_t_before_first_r_is_an_extra_not_an_index_shift(tmp_path: Path):
    """Fifteen R and fifteen T, with T[0] before R[0]. Index alignment would keep it."""
    folder = tmp_path / "gt"
    folder.mkdir()
    r_peaks = [200 + 40 * i for i in range(15)]
    t_offsets = [r_peaks[0] - 30] + [r_peaks[i] + 20 for i in range(14)]
    row = {
        "R_onsets": [peak - 10 for peak in r_peaks],
        "R_peaks": r_peaks,
        "R_offsets": [peak + 10 for peak in r_peaks],
        "T_onsets": [sample - 5 for sample in t_offsets],
        "T_peaks": [sample - 2 for sample in t_offsets],
        "T_offsets": t_offsets,
        "P_onsets": [],
        "P_peaks": [],
        "P_offsets": [],
    }
    label = {
        "dataset": "ludb",
        "record_id": "tshift",
        "n_samples": 1200,
        "channels": ["II", "V5"],
        "delineation": {"II": row, "V5": row},
    }
    (folder / "label.json").write_text(json.dumps(label), encoding="utf-8")
    signal = _zeros(1200, "II", "V5")
    signal["metadata"] = {
        "dataset": "ludb",
        "record_id": "tshift",
        "source_path": str(folder),
        "window_start_sample": 0,
    }
    cleaned, beats = GroundTruthLudbDelineator().delineate(signal)
    assert len(beats) == 15
    assert t_offsets[0] not in [beat.leads.get("II", {}).get("T_offsets") for beat in beats]
    assert cleaned["metadata"]["fiducial_extras"]["II"]["T_offsets"] >= 1


def test_every_lead_failed_is_retried_not_durable_no_qrs():
    signal = _zeros(800, "II", "V5")
    signal["channels"]["II"][:] = np.linspace(0, 1, 800)
    signal["channels"]["V5"][:] = np.linspace(0, 1, 800)
    calls = {"n": 0}
    delineator = NeuroKitDelineator()

    def parameters(payload):
        calls["n"] += 1
        empty = np.array([], dtype=float)
        return (
            payload,
            {lead: {"R_peaks": empty} for lead in payload["channels"]},
            set(payload["channels"]),
        )

    delineator.get_ecg_parameters = parameters
    cleaned, beats = delineator.delineate(signal)
    assert beats == []
    assert cleaned["metadata"]["delineation_status"] != NO_QRS_STATUS
    from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS

    assert cleaned["metadata"]["delineation_status"] == DELINEATION_MISSING_STATUS
    loaded = LoadedSignal(
        signal_id="synthetic:failed",
        source_kind="upload",
        label="failed",
        sampling_rate=500,
        lead_names=["II", "V5"],
        signal=signal["channels"],
    )
    cache = SignalDelineationCache(n_samples=800)
    fill_delineation(
        cache=cache,
        delineator=delineator,
        selected_strategy="NeurokitDwt",
        loaded_signal=loaded,
        full_channels=signal["channels"],
        start=0,
        end=800,
        n_samples=800,
        fs=500,
        source_path=None,
        signal_id=loaded.signal_id,
        persist=False,
    )
    assert cache.delineation_status != NO_QRS_STATUS
    assert cache.covers_no_qrs(0, 800) is False
    fill_delineation(
        cache=cache,
        delineator=delineator,
        selected_strategy="NeurokitDwt",
        loaded_signal=loaded,
        full_channels=signal["channels"],
        start=0,
        end=800,
        n_samples=800,
        fs=500,
        source_path=None,
        signal_id=loaded.signal_id,
        persist=False,
    )
    assert calls["n"] == 3


def test_evaluate_recording_does_not_score_no_qrs():
    from symptom_detection.evaluate_recording import evaluate_recording

    class _NoQrs:
        def delineate(self, signal):
            cleaned = {
                "sampling_rate": signal["sampling_rate"],
                "channels": signal["channels"],
                "metadata": {"delineation_status": NO_QRS_STATUS, "beat_policy": BEAT_POLICY},
            }
            return cleaned, []

    result = evaluate_recording(_zeros(200, "II"), delineator=_NoQrs())
    assert result["not_evaluable"] is True
    assert result["rules"] is None
    assert result["beats"] == []


def test_example_ecg_refuses_no_qrs(monkeypatch, tmp_path: Path):
    from symptom_detection.ecg_scripts import ScriptError, load_example_ecg
    import symptom_detection.ecg_scripts as scripts

    monkeypatch.setattr(scripts, "EXAMPLE_CACHE", tmp_path / "example")

    class _NoQrs:
        def delineate(self, signal):
            return {
                "sampling_rate": signal["sampling_rate"],
                "channels": signal["channels"],
                "metadata": {"delineation_status": NO_QRS_STATUS},
            }, []

    monkeypatch.setattr(
        "delineation.signal_utils.load_default_signal",
        lambda: (np.zeros((2, 1000)), 500, ["II", "V5"]),
    )
    monkeypatch.setattr(
        "symptom_detection.delineation_runtime.get_delineator",
        lambda name=None: (_NoQrs(), "NeurokitDwt"),
    )
    with pytest.raises(ScriptError, match="no_qrs"):
        load_example_ecg()


def test_window_selects_anchor_without_r_and_keeps_t_past_the_slot(monkeypatch):
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

    beat = HeartbeatRecord(
        beat_id=0,
        boundary=BeatBoundary(4700, 5100),
        leads={"II": {"T_offsets": 5100}},
        anchor=4900,
    )
    cache = SignalDelineationCache()
    cache.add_beats([beat], 0, 6000)
    owned = cache.select_owned_beats(0, 5000, 0, 6000)
    assert len(owned) == 1
    assert owned[0].anchor == 4900
    assert owned[0].leads["II"]["T_offsets"] == 5100
    window = cache.select_window_beats(0, 5000)
    assert len(window) == 1

    seen: dict = {}

    def capture(*args, **kwargs):
        ir = args[3] if len(args) > 3 else kwargs.get("delineation_ir")
        seen["t"] = ir.beats[0].leads["II"]["T_offsets"]
        return empty_rules()

    monkeypatch.setattr("symptom_detection.signal_eval.build_rules_payload", capture)
    channels = {"II": np.linspace(0, 1, 6000)}
    loaded = LoadedSignal(
        signal_id="synthetic:stitch",
        source_kind="upload",
        label="stitch",
        sampling_rate=500,
        lead_names=["II"],
        signal={"II": channels["II"]},
    )

    class _Store:
        def lookup(self, _slot):
            return None

        def drop_slot(self, _slot):
            return None

        def store(self, *_args, **_kwargs):
            return None

    materialize_slots(
        slot_indexes=[0, 1],
        n_samples=6000,
        fs=500,
        full_channels=channels,
        cache=cache,
        delineator=NeuroKitDelineator(),
        loaded_signal=loaded,
        graph_path=Path("unused.graphml"),
        subject=None,
        patient_quote_lookup=None,
        rule_store=_Store(),
        kb_stale=False,
    )
    assert seen["t"] == 5100


def test_zero_width_span_and_last_sample_belong_to_a_beat():
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord, beat_index_for_sample, qrs_anchored_spans

    spans = qrs_anchored_spans([0, 1], 6)
    assert spans[0] == (0, 0)
    assert BeatBoundary(0, 0).contains(0)
    beats = [
        HeartbeatRecord(0, BeatBoundary(*spans[0]), anchor=0),
        HeartbeatRecord(1, BeatBoundary(*spans[1]), anchor=1),
    ]
    assert beat_index_for_sample(beats, 0) == 0
    assert beat_index_for_sample(beats, 5) == 1
    edge = qrs_anchored_spans([3, 5], 5)
    assert edge[-1][1] == 4
    last = HeartbeatRecord(1, BeatBoundary(*edge[-1]), anchor=5)
    first = HeartbeatRecord(0, BeatBoundary(*edge[0]), anchor=3)
    assert beat_index_for_sample([first, last], 4) == 1


def test_selection_restores_no_qrs_ranges():
    artifact = {
        "beats": [],
        "coverage": [[0, 40]],
        "no_qrs_ranges": [[0, 40]],
        "delineation_status": NO_QRS_STATUS,
        "beat_policy": BEAT_POLICY,
        "produced_fiducials": ["R_peaks"],
        "lead_status": {"II": "delineated"},
        "strategy": "NeurokitDwt",
    }
    cache = cache_from_selection(artifact)
    assert cache.covers_no_qrs(0, 40)
    assert cache.delineation_status == NO_QRS_STATUS


def _cache_of(cleaned: dict, beats: list) -> SignalDelineationCache:
    cache = SignalDelineationCache()
    cache.add_beats(beats, 0, 10_000)
    cache.absorb_segmentation(cleaned.get("metadata"))
    return cache


def _paint(n: int, spans: list[tuple[int, int, int]]) -> np.ndarray:
    frame = np.zeros(n, dtype=np.int16)
    for start, end, class_id in spans:
        frame[start : end + 1] = class_id
    return frame


def _signal_for_frames(frames: dict[str, np.ndarray]) -> dict:
    channels = {}
    for lead, frame in frames.items():
        series = np.zeros(frame.shape[0], dtype=float)
        series[frame == FRAME_QRS] = 1.0
        series[frame == FRAME_P] = 0.15
        series[frame == FRAME_T] = 0.4
        in_run = False
        start = 0
        padded = list(frame) + [0]
        for index, value in enumerate(padded):
            if value == FRAME_QRS and not in_run:
                in_run = True
                start = index
            elif value != FRAME_QRS and in_run:
                series[(start + index - 1) // 2] = 2.0
                in_run = False
        channels[lead] = series
    return _signal(channels)


def _frame_for(series: np.ndarray, frames: dict[str, np.ndarray]) -> np.ndarray:
    peaks = set(np.where(np.asarray(series) >= 1.5)[0].tolist())
    for frame in frames.values():
        expected: set[int] = set()
        in_run = False
        start = 0
        for index, value in enumerate(list(frame) + [0]):
            if value == FRAME_QRS and not in_run:
                in_run = True
                start = index
            elif value != FRAME_QRS and in_run:
                expected.add((start + index - 1) // 2)
                in_run = False
        if peaks == expected:
            return frame
    raise AssertionError(f"no recorded frame for peaks {sorted(peaks)}")
