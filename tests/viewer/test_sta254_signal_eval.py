"""STA-254: slot/delineation helpers moved out of app; output matches master.

Saved record only. No model runs and no LLM calls. No patient or report text.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from symptom_detection.delineation_cache import beat_r_peak_sample, clear_cache, get_cache
from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sta254_master_slots.json"
SIGNAL_ID = "uploaded:ptb_xl/00400_hr"


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_moved_slot_and_delineation_match_master_fixture(tmp_path: Path, monkeypatch) -> None:
    import symptom_detection.delineation_cache as delin_mod
    import app.signal_service  # noqa: F401  binds source_for and companion JSON
    from app.config import settings
    from symptom_detection.signal_eval import (
        beats_for_slot_peaks,
        fill_delineation,
        get_delineator,
        load_signal,
        overlapped_slot_bounds,
        recording_sample_count,
        resolve_signal_path,
        slice_channels,
        window_delineation_status,
    )

    expected = _load_fixture()
    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delineation_cache")
    clear_cache()

    loaded = load_signal(SIGNAL_ID, settings.signal_root_resolved, settings.uploaded_signal_root_resolved)
    full_channels = {lead: np.asarray(values) for lead, values in loaded.signal.items()}
    n_samples = recording_sample_count(full_channels)
    fs = int(loaded.sampling_rate)
    window_start = int(expected["window_start"])
    window_end = int(expected["window_end"])
    slot_indexes, union_start, union_end = overlapped_slot_bounds(
        window_start, window_end, n_samples, fs
    )
    _kind, source_path = resolve_signal_path(
        SIGNAL_ID, settings.signal_root_resolved, settings.uploaded_signal_root_resolved
    )
    delineator, selected_strategy = get_delineator(expected["strategy"])
    cache = get_cache(
        loaded.signal_id,
        selected_strategy,
        source_mtime=float(source_path.stat().st_mtime),
        n_samples=n_samples,
        content_hash="sta254-test",
    )
    fill_delineation(
        cache=cache,
        delineator=delineator,
        selected_strategy=selected_strategy,
        loaded_signal=loaded,
        full_channels=full_channels,
        start=union_start,
        end=union_end,
        n_samples=n_samples,
        fs=fs,
        source_path=source_path,
        signal_id=loaded.signal_id,
        persist=False,
    )
    peaks = [int(p) for p in cache.owned_r_peaks(union_start, union_end)]
    beats = beats_for_slot_peaks(peaks, fs)
    status = window_delineation_status(
        channels=full_channels,
        start=union_start,
        end=union_end,
        r_peaks=peaks,
    )
    sliced = slice_channels(full_channels, union_start, min(union_start + 8, union_end))
    slice_checksum = {
        lead: [round(float(x), 6) for x in np.asarray(values)[:8].tolist()]
        for lead, values in list(sliced.items())[:3]
    }
    beat_peaks = []
    for beat in cache.beats:
        peak = beat_r_peak_sample(beat)
        if peak is not None and union_start <= int(peak) < union_end:
            beat_peaks.append(int(peak))

    assert fs == expected["fs"]
    assert n_samples == expected["n_samples"]
    assert loaded.source_kind == expected["source_kind"]
    assert list(loaded.lead_names) == expected["lead_names"]
    assert selected_strategy == expected["strategy"]
    assert slot_indexes == expected["slot_indexes"]
    assert union_start == expected["union_start"]
    assert union_end == expected["union_end"]
    assert peaks == expected["owned_r_peaks"]
    assert beats == expected["beats_for_slot_peaks"]
    assert status == expected["window_delineation_status"]
    assert slice_checksum == expected["slice_checksum"]
    assert beat_peaks == expected["beat_r_peaks_in_union"]
    assert [[int(a), int(b)] for a, b in cache.covered_ranges] == expected["covered_ranges"]


def test_load_signal_uses_injected_source_for_not_path_constants(
    tmp_path: Path, monkeypatch
) -> None:
    """Settings-overridden roots must go through injected source_for."""
    from app.config import settings
    from app.signal_sources import source_for
    from ecgpipeline.paths import PROCESSED_ROOT, UPLOADED_ROOT
    from symptom_detection.signal_eval import (
        _SOURCE_FOR,
        load_signal,
        resolve_signal_path,
        set_source_for,
    )

    signal_root = tmp_path / "processed"
    uploaded_root = tmp_path / "uploaded"
    rec = uploaded_root / "sta254ov" / "rec1"
    rec.mkdir(parents=True)
    samples = np.arange(12 * 40, dtype=np.float32).reshape(12, 40)
    np.save(rec / SIGNAL_FILENAME, samples)
    (rec / LABEL_FILENAME).write_text(
        json.dumps({"fs": 500, "channels": [
            "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"
        ]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "signal_root", signal_root)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded_root)
    signal_id = "uploaded:sta254ov/rec1"

    import symptom_detection.signal_eval as eval_mod

    monkeypatch.setattr(eval_mod, "_SOURCE_FOR", None)
    with pytest.raises(TypeError, match="source_for resolver is required"):
        load_signal(signal_id, signal_root, uploaded_root)

    set_source_for(source_for)
    loaded = load_signal(signal_id, signal_root, uploaded_root)
    _kind, npy_path = resolve_signal_path(signal_id, signal_root, uploaded_root)
    assert loaded.sampling_rate == 500
    assert loaded.signal["I"].shape == (40,)
    assert npy_path.resolve() == (rec / SIGNAL_FILENAME).resolve()
    assert not npy_path.resolve().is_relative_to(Path(UPLOADED_ROOT).resolve())
    assert not npy_path.resolve().is_relative_to(Path(PROCESSED_ROOT).resolve())
    assert eval_mod._SOURCE_FOR is not None
    del _SOURCE_FOR


def test_reasoning_and_engine_do_not_import_app_signal_service() -> None:
    offenders: list[str] = []
    for package in ("reasoning", "symptom_detection", "delineation", "evaluation"):
        root = SRC_ROOT / package
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if "app.signal_service" in text:
                offenders.append(path.relative_to(SRC_ROOT).as_posix())
    assert offenders == []
