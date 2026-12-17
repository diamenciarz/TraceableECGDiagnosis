"""STA-154: signal-check phase, inspect_beat_signal, fiducial/feature edits, math rerun."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from tests.helpers.beat_rows import samples_from_rows
from symptom_detection.analysis_window import padded_range, slot_bounds
from symptom_detection.delineation_cache import SignalDelineationCache, beat_r_peak_sample, cache_key, clear_cache
from symptom_detection.delineation_cache import CACHE as DELINEATION_MEM
from reasoning.diagnosis_timeline import combine_slot_snapshots
from reasoning.report_model import STANDARD_LEADS
from graph_building.graph_saving import save_graphml
from reasoning.case_reads import case_reads
from reasoning.harness import (
    ScriptedChatModel,
    idle_signal_check_script,
    seed_zero_beat_run,
)
from reasoning.rerun import (
    RerunWindow,
    SlotWindow,
    bind_rerun_window,
    rerun_math,
    _evaluate_slot,
    _window_beats_from_slots,
)
from reasoning.run_overrides import (
    BY_SIGNAL_CHECK,
    KIND_FEATURE,
    KIND_FIDUCIAL,
    append_entry,
    load_overrides,
    units_payload,
)
from reasoning.run_state import CASE_STORE, discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run
from reasoning.signal_check import (
    make_signal_check_tools,
    run_signal_check_phase,
)
from reasoning.tool_catalog import lead_tool_names
from reasoning.turn_loop import load_package_config
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.ecg_features import MM_PER_MV

WIDE_QRS_ID = "Wide_QRS"
QRS_NODE = "QRS_duration_lead_V1"
AMP_NODE = "R_amplitude_lead_V1"
ST_NODE = "ST_deviation_J_point_lead_V3"
QRS_RULE = "wide_qrs_rule"
AMP_RULE = "amp_rule"
ST_RULE = "st_rule"
FS = 500
N_SAMPLES = 2000


def _leads() -> list[str]:
    return list(STANDARD_LEADS)


def _qrs_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node(
        QRS_NODE,
        type="ECG",
        ecg_feature={"name": "QRS_duration", "lead": "V1"},
        unit="ms",
    )
    graph.add_node(
        AMP_NODE,
        type="ECG",
        ecg_feature={"name": "R_amplitude", "lead": "V1"},
        unit="mV",
    )
    graph.add_node(
        ST_NODE,
        type="ECG",
        ecg_feature={"name": "ST_deviation_J_point", "lead": "V3"},
        unit="mm",
    )
    graph.add_node(QRS_RULE, type="Rule", formula=f"{QRS_NODE} >= 120")
    graph.add_node(AMP_RULE, type="Rule", formula=f"{AMP_NODE} >= 0")
    graph.add_node(ST_RULE, type="Rule", formula=f"{ST_NODE} >= 1")
    graph.add_node(WIDE_QRS_ID, type="Diagnosis", Name="Wide QRS")
    graph.add_node("ST_Elevation", type="Diagnosis", Name="ST elevation")
    graph.add_edge(QRS_NODE, QRS_RULE, relationship="triggers")
    graph.add_edge(QRS_RULE, WIDE_QRS_ID, relationship="results_in")
    graph.add_edge(AMP_NODE, AMP_RULE, relationship="triggers")
    graph.add_edge(ST_NODE, ST_RULE, relationship="triggers")
    graph.add_edge(ST_RULE, "ST_Elevation", relationship="results_in")
    return graph


def _beat(beat_id: int, start: int, peak: int) -> HeartbeatRecord:
    onset = peak - 20
    offset = peak + 20
    return HeartbeatRecord(
        beat_id=beat_id,
        boundary=BeatBoundary(start, start + 400),
        leads={
            "V1": {
                "P_offsets": onset - 20,
                "R_onsets": onset,
                "R_peaks": peak,
                "R_offsets": offset,
            },
            "V3": {
                "P_offsets": onset - 20,
                "R_onsets": onset,
                "R_peaks": peak,
                "R_offsets": offset,
            },
        },
    )


def _cleaned(fs: int = FS, n_samples: int = N_SAMPLES) -> dict[str, np.ndarray]:
    channels = {lead: np.zeros(n_samples, dtype=float) for lead in _leads()}
    for peak in (420, 920, 1420):
        channels["V1"][peak] = 1.2
        channels["V3"][peak] = 0.4
        channels["V3"][peak + 20] = 0.05
    return channels


def _slot_window(cleaned: dict[str, np.ndarray], beats: list[HeartbeatRecord], fs: int = FS) -> SlotWindow:
    n_samples = int(len(next(iter(cleaned.values()))))
    start, end = slot_bounds(0, n_samples, fs)
    measure_start, measure_end = padded_range(start, end, n_samples, fs)
    return SlotWindow(
        slot_index=0,
        start=start,
        end=end,
        measure_start=measure_start,
        measure_end=measure_end,
        owned_beats=beats,
        cleaned=cleaned,
        r_peaks_abs=[int(beat_r_peak_sample(beat) or 0) + measure_start for beat in beats],
    )


def _rerun_window(graph: nx.DiGraph | None = None) -> RerunWindow:
    cleaned = _cleaned()
    beats = [_beat(0, 200, 420), _beat(1, 700, 920), _beat(2, 1200, 1420)]
    slot = _slot_window(cleaned, beats)
    return RerunWindow(
        graph=graph if graph is not None else _qrs_graph(),
        fs=FS,
        n_samples=N_SAMPLES,
        lead_names=_leads(),
        slots=[slot],
        signal_id="uploaded:demo/signal_check",
        slot_range="all",
        union_start=0,
        window_start_s=0.0,
        window_end_s=float(N_SAMPLES) / float(FS),
    )


def _evaluate(window: RerunWindow) -> list[dict]:
    beats = _window_beats_from_slots(window.slots, window.fs, [])
    snaps = [
        _evaluate_slot(window, slot, entries=[], window_beats=beats) for slot in window.slots
    ]
    combined = combine_slot_snapshots(snaps, index_origin=window.union_start)
    rules = combined.get("rules") if isinstance(combined.get("rules"), dict) else {}
    return list(rules.get("visualization") or [])


def _seed_window_run(tmp_path: Path, window: RerunWindow):
    viz = _evaluate(window)
    beats = _window_beats_from_slots(window.slots, window.fs, [])
    state = seed_reasoning_run(
        tmp_path / "run",
        graph=window.graph,
        visualization=viz,
        beats=beats,
        signal_id=window.signal_id,
        fs=window.fs,
        slot_range="all",
        window_start_s=window.window_start_s,
        window_end_s=window.window_end_s,
        config=load_package_config(),
        persist=True,
    )
    bind_rerun_window(state.run_dir, window)
    return state, viz


def _feature_values(case: dict, node_id: str) -> dict[str, float]:
    row = (case_reads(case).get("features") or {}).get(node_id) or {}
    raw = row.get("values") if isinstance(row.get("values"), dict) else {}
    return {
        str(key): float(value)
        for key, value in raw.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _rule_values(case: dict, rule_id: str) -> list:
    row = (case_reads(case).get("rules") or {}).get(rule_id) or {}
    value = row.get("value")
    if isinstance(value, list):
        return list(value)
    outputs = row.get("outputs") if isinstance(row.get("outputs"), dict) else {}
    if outputs:
        return [outputs.get(str(index)) for index in sorted(outputs, key=lambda item: int(item) if str(item).isdigit() else 0)]
    return []


def _tool(tools: list, name: str):
    return next(item for item in tools if getattr(item, "name", None) == name)


def test_lead_does_not_mount_signal_check_write_tools():
    names = set(lead_tool_names("V8"))
    assert "move_fiducial" not in names
    assert "set_feature_value" not in names
    assert "finish_signal_check" not in names
    assert "inspect_beat_signal" not in names


def test_reasons_are_required(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        tools = make_signal_check_tools(state, {})
        missing_fiducial = _tool(tools, "move_fiducial").invoke(
            {
                "lead": "V1",
                "beat": 0,
                "fiducial": "R_peaks",
                "sample": 430,
                "reason": "",
            }
        )
        assert missing_fiducial.startswith("Error: reason:")
        missing_feature = _tool(tools, "set_feature_value").invoke(
            {
                "feature": "st_deviation_j_point",
                "lead": "V3",
                "beats": "all",
                "value": 1.0,
                "reason": "",
            }
        )
        assert missing_feature.startswith("Error: reason:")
        assert load_overrides(state)["entries"] == []
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_inspect_beat_signal_returns_sparse_delineation_and_aligned_samples(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        tools = make_signal_check_tools(state, {})
        raw = _tool(tools, "inspect_beat_signal").invoke({"lead": "V1", "beat": 0})
        payload = json.loads(raw)
        assert payload["lead"] == "V1"
        assert len(payload["beats"]) == 1
        first = payload["beats"][0]
        assert first["sample_rate_hz"] == FS
        assert first["units"] == units_payload()
        assert first["units"]["mm_per_mV"] == MM_PER_MV
        assert "indexes" not in first and "values" not in first
        assert all(len(row) <= 11 for row in first["rows"])
        samples = samples_from_rows(first["rows"])
        assert samples
        delineation = first["delineation"]
        assert "r_peak" in delineation
        assert "r_onset" in delineation
        assert "r_offset" in delineation
        assert "P_peaks" not in delineation
        assert "p_peak" not in delineation
        peak = delineation["r_peak"]
        assert peak in samples
        assert samples[peak] == pytest.approx(1.2)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_fiducial_edit_changes_dependent_feature_and_rule_leaves_unrelated_unchanged(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        before = state.read().payload(CASE_STORE)
        qrs_before = _feature_values(before, QRS_NODE)
        amp_before = _feature_values(before, AMP_NODE)
        assert qrs_before["0"] == pytest.approx(80.0)
        assert amp_before["0"] == pytest.approx(1.2)

        tools = make_signal_check_tools(state, {})
        moved = json.loads(
            _tool(tools, "move_fiducial").invoke(
                {
                    "lead": "V1",
                    "beat": 0,
                    "fiducial": "R_offsets",
                    "sample": 470,
                    "reason": "R offset sits 30 samples too early; the J point is later.",
                }
            )
        )
        assert moved["kind"] == KIND_FIDUCIAL
        assert moved["by"] == BY_SIGNAL_CHECK
        assert moved["old"] == 440
        assert moved["new"] == 470

        result = rerun_math(state, load_overrides(state), window=window)
        assert result.reran is True
        after = state.read().payload(CASE_STORE)
        qrs_after = _feature_values(after, QRS_NODE)
        amp_after = _feature_values(after, AMP_NODE)
        assert qrs_after["0"] == pytest.approx(140.0)
        assert qrs_after["1"] == pytest.approx(qrs_before["1"])
        assert amp_after == amp_before
        rule_after = _rule_values(after, QRS_RULE)
        assert rule_after
        assert bool(rule_after[0]) is True
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_feature_override_propagates_through_rule_via_cache(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        before = _rule_values(state.read().payload(CASE_STORE), ST_RULE)
        assert before
        assert not any(bool(item) for item in before)

        tools = make_signal_check_tools(state, {})
        override = json.loads(
            _tool(tools, "set_feature_value").invoke(
                {
                    "feature": "st_deviation_j_point",
                    "lead": "V3",
                    "beats": "all",
                    "value": 1.0,
                    "reason": "100 mm is a baseline artefact; neighbouring leads read about 1 mm.",
                }
            )
        )
        assert override["kind"] == KIND_FEATURE
        assert override["by"] == BY_SIGNAL_CHECK

        result = rerun_math(state, load_overrides(state), window=window)
        assert result.reran is True
        st_after = _feature_values(state.read().payload(CASE_STORE), ST_NODE)
        assert st_after
        assert all(value == pytest.approx(1.0) for value in st_after.values())
        rule_after = _rule_values(state.read().payload(CASE_STORE), ST_RULE)
        assert rule_after
        assert all(bool(item) for item in rule_after)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_rerun_does_not_write_delineation_or_rule_cache(tmp_path: Path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod

    delin_dir = tmp_path / "generated" / "delineation"
    rule_dir = tmp_path / "generated" / "rules"
    monkeypatch.setattr(delin_mod, "CACHE_DIR", delin_dir)
    monkeypatch.setattr(rule_mod, "CACHE_DIR", rule_dir)
    delin_dir.mkdir(parents=True)
    rule_dir.mkdir(parents=True)
    sentinel = delin_dir / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    before = {path: (path.stat().st_mtime_ns, path.stat().st_size) for path in tmp_path.rglob("*") if path.is_file()}

    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "run", window)
    try:
        append_entry(
            state,
            {
                "kind": KIND_FIDUCIAL,
                "lead": "V1",
                "beat": 0,
                "fiducial": "R_offsets",
                "old": 440,
                "new": 470,
                "reason": "J point is later.",
                "by": BY_SIGNAL_CHECK,
            },
        )
        rerun_math(state, load_overrides(state), window=window)
        after = {path: (path.stat().st_mtime_ns, path.stat().st_size) for path in tmp_path.rglob("*") if path.is_file()}
        cache_files = [path for path in after if "generated" in path.parts]
        for path in cache_files:
            assert after[path] == before.get(path, after[path]) or path.name == "sentinel.txt"
        assert sentinel.read_text(encoding="utf-8") == "keep"
        assert list(delin_dir.glob("**/*.pkl")) == []
        assert list(rule_dir.glob("**/*.pkl")) == []
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_phase_0_with_no_suspicious_features_finishes_without_edits_or_rerun(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "phase0")
    try:
        fake = ScriptedChatModel(responses=idle_signal_check_script())
        payload = run_signal_check_phase(state, llm=fake, model_name="scripted-fake")
        assert payload["finished"] is True
        assert payload["entries"] == []
        assert payload["reran"] is False
        assert "No suspicious features" in payload["summary"]
        names = fake.captured_tool_names
        assert "finish_signal_check" in names
        assert "decide" not in names
        assert "return_result" not in names
    finally:
        discard_reasoning_run_state(state.run_dir)


def _write_recording(tmp_path: Path) -> tuple[str, Path, Path, Path]:
    uploaded = tmp_path / "uploaded" / "demo" / "sc1"
    uploaded.mkdir(parents=True)
    graph_root = tmp_path / "graphs"
    graph_root.mkdir()
    leads = _leads()
    label = {"fs": FS, "channels": leads, "record_id": "sc1"}
    (uploaded / "label.json").write_text(json.dumps(label), encoding="utf-8")
    matrix = np.vstack([_cleaned()[lead] for lead in leads])
    np.save(uploaded / "signal.npy", matrix)
    graph_path = graph_root / "qrs.graphml"
    save_graphml(_qrs_graph(), graph_path)
    return "uploaded:demo/sc1", graph_root, tmp_path / "uploaded", graph_path


def test_fiducial_edit_on_fixture_recording_does_not_touch_shared_caches(tmp_path: Path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "generated" / "delineation")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "generated" / "rules")
    clear_cache()
    rule_mod.clear_rule_cache()

    signal_id, graph_root, uploaded_root, graph_file = _write_recording(tmp_path)
    npy = uploaded_root / "demo" / "sc1" / "signal.npy"
    beats = [_beat(0, 200, 420), _beat(1, 700, 920), _beat(2, 1200, 1420)]
    absolute = []
    for beat in beats:
        absolute.append(
            HeartbeatRecord(
                beat_id=beat.beat_id,
                boundary=BeatBoundary(beat.boundary.start, beat.boundary.end),
                leads={lead: dict(feats) for lead, feats in beat.leads.items()},
            )
        )
    DELINEATION_MEM[cache_key(signal_id, "FakeStrategy")] = SignalDelineationCache(
        covered_ranges=[(0, N_SAMPLES)],
        beats=absolute,
        source_mtime=float(npy.stat().st_mtime),
        n_samples=N_SAMPLES,
    )

    class _Delineator:
        pass

    monkeypatch.setattr(
        "symptom_detection.signal_eval.get_delineator",
        lambda _strategy=None: (_Delineator(), "FakeStrategy"),
    )
    monkeypatch.setattr("symptom_detection.signal_eval.rule_patient", lambda *_args, **_kwargs: ("", {}))

    state = seed_reasoning_run(
        tmp_path / "rec_run",
        graph_path="qrs.graphml",
        recording_id=signal_id,
        signal_id=signal_id,
        slot_range="all",
        graph_root=graph_root,
        signal_root=tmp_path / "signals",
        uploaded_root=uploaded_root,
        persist=True,
    )
    try:
        def _cache_stamp() -> dict[str, tuple[int, int]]:
            stamp = {}
            for folder in (tmp_path / "generated" / "delineation", tmp_path / "generated" / "rules"):
                if not folder.exists():
                    continue
                for path in folder.rglob("*"):
                    if path.is_file():
                        stamp[str(path.relative_to(tmp_path))] = (path.stat().st_mtime_ns, path.stat().st_size)
            return stamp

        before = _cache_stamp()
        qrs_before = _feature_values(state.read().payload(CASE_STORE), QRS_NODE)
        amp_before = _feature_values(state.read().payload(CASE_STORE), AMP_NODE)
        assert qrs_before
        assert qrs_before[min(qrs_before)] == pytest.approx(80.0)

        window = _rerun_window(graph=state.read().payload(CASE_STORE) and _qrs_graph())
        bind_rerun_window(state.run_dir, window)
        append_entry(
            state,
            {
                "kind": KIND_FIDUCIAL,
                "lead": "V1",
                "beat": 0,
                "fiducial": "R_offsets",
                "old": 440,
                "new": 470,
                "reason": "J point is later.",
                "by": BY_SIGNAL_CHECK,
            },
        )
        rerun_math(state, load_overrides(state), window=window)
        after = _cache_stamp()
        assert after == before
        qrs_after = _feature_values(state.read().payload(CASE_STORE), QRS_NODE)
        amp_after = _feature_values(state.read().payload(CASE_STORE), AMP_NODE)
        assert qrs_after["0"] == pytest.approx(140.0)
        assert amp_after == amp_before
    finally:
        discard_reasoning_run_state(state.run_dir)
        clear_cache()
        rule_mod.clear_rule_cache()


CASE_B_PATIENT = {"age": 61, "chest_pain": True, "systolic_blood_pressure": 138}


def test_sta487_signal_check_rerun_keeps_case_b_patient_values(tmp_path: Path):
    """The mapped values handed in at seed stay available and readable after the math rerun."""
    from reasoning.read_tools import read_patient

    graph = _qrs_graph()
    for name in CASE_B_PATIENT:
        graph.add_node(name, type="Patient")
    window = _rerun_window(graph)
    viz = _evaluate(window)
    beats = _window_beats_from_slots(window.slots, window.fs, [])
    state = seed_reasoning_run(
        tmp_path / "run",
        graph=graph,
        visualization=viz,
        beats=beats,
        signal_id=window.signal_id,
        fs=window.fs,
        slot_range="all",
        window_start_s=window.window_start_s,
        window_end_s=window.window_end_s,
        config=load_package_config(),
        persist=True,
        labels={"patient_values": dict(CASE_B_PATIENT)},
        patient_values=dict(CASE_B_PATIENT),
        patient_values_mode="exact",
    )
    bind_rerun_window(state.run_dir, window)
    try:
        before = state.read().payload(CASE_STORE)
        assert sorted((before["evaluability"]["patient_fields"])["available"]) == sorted(CASE_B_PATIENT)
        tools = make_signal_check_tools(state, {})
        _tool(tools, "move_fiducial").invoke(
            {
                "lead": "V1",
                "beat": 0,
                "fiducial": "R_offsets",
                "sample": 470,
                "reason": "R offset sits 30 samples too early; the J point is later.",
            }
        )
        assert rerun_math(state, load_overrides(state), window=window).reran is True
        after = state.read().payload(CASE_STORE)
        fields = after["evaluability"]["patient_fields"]
        assert sorted(fields["available"]) == sorted(CASE_B_PATIENT)
        assert not set(CASE_B_PATIENT) & set(fields["missing"])
        assert after["labels"]["patient_values"] == CASE_B_PATIENT
        read = json.loads(read_patient(after, ["age", "chest_pain", "systolic_blood_pressure"]))
        text = json.dumps(read)
        for value in ("61", "138"):
            assert value in text
        assert "true" in text.lower()
    finally:
        discard_reasoning_run_state(state.run_dir)
