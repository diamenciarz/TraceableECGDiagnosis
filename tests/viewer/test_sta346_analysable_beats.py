"""STA-346: case/report beat count comes from delineation, not an empty list."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np

from app.case_session import start_case_session
from reasoning.report_render import render_code_sections
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.delineation_cache import clear_cache
from symptom_detection.rule_cache import clear_rule_cache
from symptom_detection.signal_eval import beats_from_evaluate_payload

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
STRATEGY = "FakeStrategy"
N_BEATS = 10
FS = 100
N_SAMPLES = 1000


def _spiky_matrix(n_samples: int, fs: int) -> np.ndarray:
    channel = np.zeros(n_samples, dtype=np.float64)
    period = max(1, int(fs))
    for sample in range(period // 2, n_samples, period):
        channel[sample] = 1.0
        if sample + 1 < n_samples:
            channel[sample + 1] = 0.3
    return np.vstack([channel] * 12)


def _write_recording(uploaded_root: Path, *, name: str) -> str:
    folder = uploaded_root / "sta346" / name
    folder.mkdir(parents=True)
    np.save(folder / "signal.npy", _spiky_matrix(N_SAMPLES, FS))
    (folder / "label.json").write_text(
        json.dumps({"fs": FS, "channels": LEADS, "record_id": name}),
        encoding="utf-8",
    )
    return f"uploaded:sta346/{name}"


def _write_graph(graph_root: Path) -> str:
    graph = nx.DiGraph()
    graph.add_node("DxNode", type="Diagnosis")
    relative = "tiny.graphml"
    path = graph_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, path)
    return relative


def _isolate_caches(tmp_path: Path, monkeypatch) -> None:
    from symptom_detection import delineation_cache as delin_mod
    from app import reasoning_cache as reason_mod
    from symptom_detection import rule_cache as rule_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "generated" / "delineation")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "generated" / "rules")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "generated" / "reasoning")
    clear_cache()
    clear_rule_cache()


def _heartbeat_records() -> list[HeartbeatRecord]:
    period = FS
    r0 = period // 2
    half = period // 2
    beats: list[HeartbeatRecord] = []
    for beat_id, sample in enumerate(range(r0, N_SAMPLES, period)):
        beats.append(
            HeartbeatRecord(
                beat_id=beat_id,
                boundary=BeatBoundary(max(0, sample - half), min(N_SAMPLES, sample + half)),
                leads={"II": {"R_peaks": sample}},
            )
        )
    return beats


def _stub_delineator(monkeypatch, beats: list[HeartbeatRecord]) -> None:
    class _Delineator:
        def delineate(self, payload):
            meta = payload.get("metadata") or {}
            offset = int(meta.get("window_start_sample") or 0)
            channels = payload["channels"]
            n = len(next(iter(channels.values())))
            window_end = offset + n
            selected = []
            for beat in beats:
                peak = int(beat.leads["II"]["R_peaks"])
                if offset <= peak < window_end:
                    rel = peak - offset
                    selected.append(
                        HeartbeatRecord(
                            beat_id=len(selected),
                            boundary=BeatBoundary(
                                max(0, beat.boundary.start - offset),
                                min(n, beat.boundary.end - offset),
                            ),
                            leads={"II": {"R_peaks": rel}},
                        )
                    )
            return payload, selected

    monkeypatch.setattr(
        "app.signal_service.get_delineator",
        lambda _strategy=None: (_Delineator(), STRATEGY),
    )
    monkeypatch.setattr("app.signal_service.rule_patient", lambda *_args, **_kwargs: ("", {}))


def test_beats_from_evaluate_payload_rebuilds_dropped_delineation_list():
    peaks = [50 + 100 * i for i in range(N_BEATS)]
    payload = {
        "heartbeat_count": N_BEATS,
        "signal": {
            "sampling_rate": FS,
            "delineation": {"II": {"R_peaks": peaks}},
        },
    }
    beats = beats_from_evaluate_payload(payload)
    assert [row["ordinal"] for row in beats] == list(range(N_BEATS))
    assert [row["r_peak_sample"] for row in beats] == peaks


def test_case_session_uses_delineation_beat_count(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    uploaded = tmp_path / "uploaded"
    graphs = tmp_path / "graphs"
    signal_id = _write_recording(uploaded, name="ten_beats")
    graph_rel = _write_graph(graphs)
    records = _heartbeat_records()
    assert len(records) == N_BEATS
    _stub_delineator(monkeypatch, records)

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": N_SAMPLES}

    session = start_case_session(
        patient_id="p-sta346",
        signal_id=signal_id,
        graph_path=graph_rel,
        graph_root=graphs,
        signal_root=tmp_path / "signals",
        uploaded_root=uploaded,
        delineation_strategy=STRATEGY,
        load_signal_fn=None,
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        evaluate_fn=None,
        synchronous=True,
    )
    case = session.case if isinstance(session.case, dict) else {}
    facts = list(case["evaluability"]["case_facts"])
    assert case["beat_index"]["count"] == N_BEATS
    assert case["evaluability"]["analysable_beats"] == N_BEATS
    assert "0 analysable beats in the window" not in facts
    assert f"{N_BEATS} analysable beats in the window" in facts

    sections = render_code_sections(case=case, ledger={"rows": {}})
    body = str(sections["technical_quality"]["body"])
    assert body == f"{N_BEATS} analysable beats in the window."
    assert "cannot be interpreted (0 analysable beats)" not in body


def test_refresh_math_recovers_beats_when_evaluate_omits_the_list(
    tmp_path: Path, monkeypatch
) -> None:
    peaks = [50 + 100 * i for i in range(N_BEATS)]

    def fake_eval(**_kwargs):
        return {
            "heartbeat_count": N_BEATS,
            "delineation_status": "ok",
            "signal": {
                "sampling_rate": FS,
                "delineation": {"II": {"R_peaks": peaks}},
            },
            "rules": {"visualization": []},
            "diagnosis_ranking": [],
        }

    monkeypatch.setattr("app.signal_service.evaluate_signal_against_graph", fake_eval)
    graph = nx.DiGraph()
    graph.add_node("DxNode", type="Diagnosis")
    graph_path = tmp_path / "tiny.graphml"
    nx.write_graphml(graph, graph_path)

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": N_SAMPLES}

    session = start_case_session(
        patient_id="p-sta346-drop",
        signal_id="uploaded:sta346/dropped",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        graph=graph,
        load_signal_fn=lambda _s: {
            "sampling_rate": FS,
            "n_samples": N_SAMPLES,
            "lead_order": ["II"],
        },
        delineate_fn=delineate_fn,
        assign_fn=lambda _s: {"assignments": []},
        evaluate_fn=None,
        synchronous=True,
    )
    case = session.case if isinstance(session.case, dict) else {}
    assert case["beat_index"]["count"] == N_BEATS
    assert case["evaluability"]["analysable_beats"] == N_BEATS
    sections = render_code_sections(case=case, ledger={"rows": {}})
    body = str(sections["technical_quality"]["body"])
    assert body == f"{N_BEATS} analysable beats in the window."
    assert "cannot be interpreted (0 analysable beats)" not in body
