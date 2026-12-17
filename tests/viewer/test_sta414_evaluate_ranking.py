"""STA-414: prerecorded per-window evaluate must not append inactive diagnoses."""

from __future__ import annotations

from pathlib import Path

from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from app.reasoning_log import snapshot_from_ranking
from app.signal_service import evaluate_signal_against_graph

from tests.viewer.sta414_helpers import _firing_graph, _isolate_caches, _write_recording

STRATEGY = "FakeStrategy"


def test_evaluate_per_window_ranking_omits_inactive_diagnoses(tmp_path: Path, monkeypatch) -> None:
    """Passing graph diagnosis names into apply_math_ranking would add ``Other``."""
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 1000
    signal_id = _write_recording(tmp_path / "uploaded", dataset="sta414", name="rank", fs=fs, n_samples=n_samples)
    graph_rel = _firing_graph(tmp_path / "graphs", name="sta414_eval.graphml").name

    class _Delineator:
        def delineate(self, payload):
            relative = 50
            beat = HeartbeatRecord(
                0,
                BeatBoundary(max(0, relative - 2), relative + 2),
                {"II": {"R_peaks": relative}},
            )
            return payload, [beat]

    monkeypatch.setattr("app.signal_service.get_delineator", lambda _s=None: (_Delineator(), STRATEGY))
    monkeypatch.setattr("app.signal_service.rule_patient", lambda *_args, **_kwargs: ("", {}))

    result = evaluate_signal_against_graph(
        graph_relative_path=graph_rel,
        signal_id=signal_id,
        graph_root=tmp_path / "graphs",
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        delineation_strategy=STRATEGY,
        window_start_sample=0,
        window_end_sample=fs * 10,
        app_reasoning_cache=False,
    )

    math = result["diagnosis_math_ranking"]
    timeline = result["signal"]["diagnosis_timeline"]
    snap = snapshot_from_ranking(math)

    assert [row["name"] for row in math] == ["Dx"]
    assert "Other" not in snap["order"]
    assert snap["order"] == ["Dx"]
    assert snap["diagnoses"]["Dx"]["active"] is True
    assert [row["name"] for row in timeline["diagnoses"]] == ["Dx"]
    assert list(timeline["values"]) == ["Dx"]
