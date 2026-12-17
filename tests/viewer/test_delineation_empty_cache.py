"""STA-131: empty or failed delineation is not cached as a valid snapshot."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np

from symptom_detection.delineation_cache import (
    DELINEATION_MISSING_STATUS,
    DELINEATION_OK_STATUS,
    SignalDelineationCache,
    cache_key,
    clear_cache,
    get_cache,
    save_cache,
)
from symptom_detection.delineation_cache import CACHE as DELINEATION_MEM
from symptom_detection.rule_cache import clear_rule_cache, get_rule_cache
from app.signal_service import evaluate_signal_against_graph

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
STRATEGY = "FakeStrategy"


def _spiky_matrix(n_samples: int, fs: int, amplitude: float = 1.0) -> np.ndarray:
    channel = np.zeros(n_samples, dtype=np.float64)
    period = max(1, int(fs))
    for sample in range(period // 2, n_samples, period):
        channel[sample] = amplitude
        if sample + 1 < n_samples:
            channel[sample + 1] = amplitude * 0.3
    return np.vstack([channel] * 12)


def _write_recording(
    uploaded_root: Path,
    *,
    dataset: str,
    name: str,
    matrix: np.ndarray,
    fs: int,
) -> tuple[str, Path]:
    folder = uploaded_root / dataset / name
    folder.mkdir(parents=True)
    npy = folder / "signal.npy"
    np.save(npy, matrix)
    (folder / "label.json").write_text(
        json.dumps({"fs": fs, "channels": LEADS, "record_id": name}),
        encoding="utf-8",
    )
    return f"uploaded:{dataset}/{name}", npy


def _write_graph(graph_root: Path, relative: str = "tiny.graphml") -> str:
    graph = nx.DiGraph()
    graph.add_node("DxNode", type="Diagnosis")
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


def _stub_delineator(monkeypatch, calls: list[int], *, beats=None, error: Exception | None = None):
    class _Delineator:
        def delineate(self, payload):
            calls.append(1)
            if error is not None:
                raise error
            return payload, list(beats or [])

    monkeypatch.setattr(
        "app.signal_service.get_delineator",
        lambda _strategy=None: (_Delineator(), STRATEGY),
    )
    monkeypatch.setattr("app.signal_service.rule_patient", lambda *_args, **_kwargs: ("", {}))


def _evaluate(tmp_path: Path, signal_id: str, graph_rel: str):
    return evaluate_signal_against_graph(
        graph_relative_path=graph_rel,
        signal_id=signal_id,
        graph_root=tmp_path / "graphs",
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        delineation_strategy=STRATEGY,
        window_start_sample=0,
        window_end_sample=None,
        app_reasoning_cache=False,
    )


def test_empty_peaks_on_spiky_signal_are_not_cached_as_valid(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 1000
    signal_id, npy = _write_recording(
        tmp_path / "uploaded",
        dataset="sta131",
        name="spiky",
        matrix=_spiky_matrix(n_samples, fs),
        fs=fs,
    )
    graph_rel = _write_graph(tmp_path / "graphs")
    calls: list[int] = []
    _stub_delineator(monkeypatch, calls)

    first = _evaluate(tmp_path, signal_id, graph_rel)
    assert first["delineation_status"] == DELINEATION_MISSING_STATUS
    assert first["heartbeat_count"] == 0
    assert calls
    first_calls = len(calls)

    cache = get_cache(
        signal_id,
        STRATEGY,
        source_mtime=float(npy.stat().st_mtime),
        n_samples=n_samples,
    )
    assert cache.window_r_peaks(0, n_samples) == []
    assert cache.uncovered(0, n_samples) == [(0, n_samples)]
    entry = get_rule_cache(signal_id, graph_rel, 0.0, cache, STRATEGY)
    assert entry.store.lookup(0) is None

    second = _evaluate(tmp_path, signal_id, graph_rel)
    assert second["delineation_status"] == DELINEATION_MISSING_STATUS
    assert len(calls) > first_calls


def test_stale_empty_coverage_is_recomputed(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 1000
    signal_id, npy = _write_recording(
        tmp_path / "uploaded",
        dataset="sta131",
        name="stale",
        matrix=_spiky_matrix(n_samples, fs),
        fs=fs,
    )
    graph_rel = _write_graph(tmp_path / "graphs")
    stale = SignalDelineationCache(
        covered_ranges=[(0, n_samples)],
        beats=[],
        source_mtime=float(npy.stat().st_mtime),
        n_samples=n_samples,
    )
    DELINEATION_MEM[cache_key(signal_id, STRATEGY)] = stale
    save_cache(signal_id, STRATEGY, stale)

    calls: list[int] = []
    _stub_delineator(monkeypatch, calls)
    result = _evaluate(tmp_path, signal_id, graph_rel)
    assert result["delineation_status"] == DELINEATION_MISSING_STATUS
    assert calls
    cache = get_cache(
        signal_id,
        STRATEGY,
        source_mtime=float(npy.stat().st_mtime),
        n_samples=n_samples,
    )
    assert cache.uncovered(0, n_samples) == [(0, n_samples)]


def test_failed_delineation_is_not_cached(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 1000
    signal_id, npy = _write_recording(
        tmp_path / "uploaded",
        dataset="sta131",
        name="boom",
        matrix=_spiky_matrix(n_samples, fs),
        fs=fs,
    )
    graph_rel = _write_graph(tmp_path / "graphs")
    calls: list[int] = []
    _stub_delineator(monkeypatch, calls, error=RuntimeError("delineator crashed"))
    result = _evaluate(tmp_path, signal_id, graph_rel)
    assert result["delineation_status"] == DELINEATION_MISSING_STATUS
    first_calls = len(calls)
    assert first_calls
    _evaluate(tmp_path, signal_id, graph_rel)
    assert len(calls) > first_calls
    cache = get_cache(
        signal_id,
        STRATEGY,
        source_mtime=float(npy.stat().st_mtime),
        n_samples=n_samples,
    )
    assert cache.uncovered(0, n_samples) == [(0, n_samples)]


def test_flat_signal_still_counts_as_zero_beats(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 1000
    signal_id, npy = _write_recording(
        tmp_path / "uploaded",
        dataset="sta131",
        name="flat",
        matrix=np.zeros((12, n_samples), dtype=np.float64),
        fs=fs,
    )
    graph_rel = _write_graph(tmp_path / "graphs")
    calls: list[int] = []
    _stub_delineator(monkeypatch, calls)
    first = _evaluate(tmp_path, signal_id, graph_rel)
    assert first["delineation_status"] == DELINEATION_OK_STATUS
    assert first["heartbeat_count"] == 0
    first_calls = len(calls)
    assert first_calls
    cache = get_cache(
        signal_id,
        STRATEGY,
        source_mtime=float(npy.stat().st_mtime),
        n_samples=n_samples,
    )
    assert cache.uncovered(0, n_samples) == []
    second = _evaluate(tmp_path, signal_id, graph_rel)
    assert second["delineation_status"] == DELINEATION_OK_STATUS
    assert len(calls) == first_calls
