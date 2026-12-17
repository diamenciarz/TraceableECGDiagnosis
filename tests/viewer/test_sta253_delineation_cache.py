"""STA-253: delineation cache moved out of app; master's on-disk format still hits.

Read/write on a saved record only. No model runs and no LLM calls.
"""

from __future__ import annotations

from ecgpipeline.content_hash import LOADING_NONE
import pickle
from dataclasses import asdict
from pathlib import Path

from symptom_detection.delineation_cache import (
    delineation_inputs,
    delineation_key,
    disk_path_for_key,
)
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.delineation_cache import (
    CACHE,
    SignalDelineationCache,
    clear_cache,
    disk_path,
    get_cache,
    save_cache,
)
from symptom_detection.delineation_cache import CACHE as DELINEATION_MEM

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
STRATEGY = "NeurokitDwt"
SIGNAL_ID = "uploaded:sta253/master"
CONTENT_HASH = "sh1:" + "ab" * 32
SOURCE_MTIME = 1.5
N_SAMPLES = 500


def _beat() -> HeartbeatRecord:
    return HeartbeatRecord(
        beat_id=0,
        boundary=BeatBoundary(10, 90),
        leads={"II": {"R_peaks": 50, "Q_peaks": 40}},
    )


def _master_payload(beat: HeartbeatRecord) -> dict:
    """On-disk body ``save_cache`` on master wrote (plus save_payload wrappers)."""
    return {
        "source_mtime": SOURCE_MTIME,
        "n_samples": N_SAMPLES,
        "covered_ranges": [(0, N_SAMPLES)],
        "beats": [asdict(beat)],
    }


def test_get_cache_hits_pickle_written_in_master_format(
    tmp_path: Path, monkeypatch
) -> None:
    import symptom_detection.delineation_cache as delin_mod

    cache_dir = tmp_path / "delineation_cache"
    monkeypatch.setattr(delin_mod, "CACHE_DIR", cache_dir)
    clear_cache()
    assert DELINEATION_MEM == {}

    beat = _beat()
    inputs = delineation_inputs(CONTENT_HASH, STRATEGY, None, loading=LOADING_NONE)
    key = delineation_key(CONTENT_HASH, STRATEGY, None, loading=LOADING_NONE)
    path = disk_path_for_key(key, cache_dir=cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = _master_payload(beat)
    body["key"] = key
    body["inputs"] = dict(inputs)
    body["signal_id"] = SIGNAL_ID
    with path.open("wb") as handle:
        pickle.dump(body, handle, protocol=pickle.HIGHEST_PROTOCOL)

    assert disk_path(SIGNAL_ID, STRATEGY, content_hash=CONTENT_HASH) == path

    hit = get_cache(
        SIGNAL_ID,
        STRATEGY,
        source_mtime=SOURCE_MTIME,
        n_samples=N_SAMPLES,
        content_hash=CONTENT_HASH,
    )
    assert hit.n_samples == N_SAMPLES
    assert hit.source_mtime == SOURCE_MTIME
    assert hit.covered_ranges == [(0, N_SAMPLES)]
    assert hit.window_r_peaks(0, N_SAMPLES) == [50]
    assert hit.beats[0].leads["II"]["Q_peaks"] == 40


def test_save_cache_then_get_cache_hits_after_memory_clear(
    tmp_path: Path, monkeypatch
) -> None:
    import symptom_detection.delineation_cache as delin_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delineation_cache")
    clear_cache()
    beat = _beat()
    entry = SignalDelineationCache(
        covered_ranges=[(0, N_SAMPLES)],
        beats=[beat],
        source_mtime=SOURCE_MTIME,
        n_samples=N_SAMPLES,
    )
    save_cache(SIGNAL_ID, STRATEGY, entry, content_hash=CONTENT_HASH)
    path = disk_path(SIGNAL_ID, STRATEGY, content_hash=CONTENT_HASH)
    assert path.is_file()
    CACHE.clear()

    loaded = get_cache(
        SIGNAL_ID,
        STRATEGY,
        source_mtime=SOURCE_MTIME,
        n_samples=N_SAMPLES,
        content_hash=CONTENT_HASH,
    )
    assert loaded.covered_ranges == [(0, N_SAMPLES)]
    assert loaded.window_r_peaks(0, N_SAMPLES) == [50]


def test_content_hash_and_label_path_follow_settings_roots(
    tmp_path: Path, monkeypatch
) -> None:
    """Settings-overridden roots must match master's ``source_for``, not path constants."""
    import hashlib
    import json

    import numpy as np

    from app.config import settings
    from app.signal_sources import source_for
    from ecgpipeline.paths import PROCESSED_ROOT, UPLOADED_ROOT
    from ecgpipeline.signal_ids import parse_signal_id
    from symptom_detection.delineation_cache import (
        _ground_truth_block,
        _resolve_content_hash,
        set_source_for,
    )
    from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME, json_path

    signal_root = tmp_path / "processed"
    uploaded_root = tmp_path / "uploaded"
    rec = uploaded_root / "sta253ov" / "rec1"
    rec.mkdir(parents=True)
    np.save(rec / SIGNAL_FILENAME, np.arange(12 * 32, dtype=np.float32).reshape(12, 32))
    delineation = {"II": {"P_peaks": [3, 7], "token": "sta253-settings-root"}}
    (rec / LABEL_FILENAME).write_text(
        json.dumps({"delineation": delineation, "fs": 500}),
        encoding="utf-8",
    )

    monkeypatch.setattr(settings, "signal_root", signal_root)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded_root)

    signal_id = "uploaded:sta253ov/rec1"
    sid = parse_signal_id(signal_id)
    master = source_for(sid)
    expected_hash = str(master.content_hash(sid) or "")
    expected_label = master.label_path(sid)
    fallback = "sh1:" + hashlib.sha256(str(signal_id).encode("utf-8")).hexdigest()

    import symptom_detection.delineation_cache as delin_mod

    monkeypatch.setattr(delin_mod, "_SOURCE_FOR", None)
    assert _resolve_content_hash(signal_id) == fallback
    assert _ground_truth_block(signal_id, "ground_truth") is None

    set_source_for(source_for)
    assert expected_hash == _resolve_content_hash(signal_id, source_for=source_for)
    assert expected_hash == _resolve_content_hash(signal_id)
    assert expected_hash != fallback
    assert expected_label == json_path(uploaded_root, "sta253ov", "rec1")
    assert expected_label.resolve() == (rec / LABEL_FILENAME).resolve()
    assert not expected_label.resolve().is_relative_to(Path(UPLOADED_ROOT).resolve())
    assert not expected_label.resolve().is_relative_to(Path(PROCESSED_ROOT).resolve())
    assert _ground_truth_block(signal_id, "ground_truth", source_for=source_for) == delineation
    assert _ground_truth_block(signal_id, "ground_truth") == delineation


def test_app_delineation_cache_and_helpers_are_gone() -> None:
    assert not (SRC_ROOT / "app" / "delineation_cache.py").exists()
    assert not (SRC_ROOT / "app" / "analysis_window.py").exists()
    assert not (SRC_ROOT / "app" / "signal_catalog.py").exists()
    assert (SRC_ROOT / "symptom_detection" / "delineation_cache.py").is_file()
    assert (SRC_ROOT / "symptom_detection" / "analysis_window.py").is_file()
    assert (SRC_ROOT / "symptom_detection" / "signal_catalog.py").is_file()
    offenders: list[str] = []
    for path in SRC_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if (
            "app.delineation_cache" in text
            or "app.analysis_window" in text
            or "app.signal_catalog" in text
        ):
            offenders.append(path.relative_to(SRC_ROOT).as_posix())
    assert offenders == []
