"""STA-255: rule cache moved out of app. V8 snapshots miss after the Kleene bump.

Read/write on a saved record only. No model runs and no LLM calls.
The pickle was written by master f7d9847 ``save_rule_cache``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from symptom_detection.delineation_cache import SignalDelineationCache, clear_cache
from symptom_detection.rule_cache import (
    RULE_MEM,
    clear_rule_cache,
    disk_path,
    get_rule_cache,
    patient_values_key,
    run_key_from_graph_path,
)

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
FIXTURE_PKL = FIXTURE_DIR / "sta255_master_rule_cache.pkl"
FIXTURE_META = FIXTURE_DIR / "sta255_master_rule_cache.json"


def _meta() -> dict:
    return json.loads(FIXTURE_META.read_text(encoding="utf-8"))


def test_get_rule_cache_misses_v8_pickle_after_kleene_bump(tmp_path: Path, monkeypatch) -> None:
    import app.analysis_job  # noqa: F401  binds cache-key helpers
    import symptom_detection.rule_cache as rule_mod

    meta = _meta()
    cache_dir = tmp_path / "rules"
    monkeypatch.setattr(rule_mod, "CACHE_DIR", cache_dir)
    dest = cache_dir / meta["relative_path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIXTURE_PKL, dest)

    clear_cache()
    clear_rule_cache()
    assert RULE_MEM == {}

    values_key = patient_values_key(meta["patient_values"])
    assert values_key == meta["patient_values_key"]
    run_key = run_key_from_graph_path(meta["graph_path"])
    assert run_key == meta["run_key"]

    delin = SignalDelineationCache(
        source_mtime=float(meta["source_mtime"]),
        n_samples=int(meta["n_samples"]),
    )
    hit = get_rule_cache(
        meta["signal_id"],
        meta["graph_path"],
        float(meta["graph_mtime"]),
        delin,
        meta["strategy"],
        scripts_hash=meta["scripts_hash"],
        patient_id=meta["patient_id"],
        patient_values_key=values_key,
    )
    snap = hit.store.lookup(0)
    assert snap is None
    assert int(getattr(hit, "cache_version", 0) or 0) == rule_mod.RULE_CACHE_VERSION
    path = disk_path(
        meta["signal_id"],
        run_key,
        meta["patient_id"],
        meta["strategy"],
        key=meta["content_key"],
    )
    assert path == dest
    assert path.is_file()


def test_missing_source_for_raises(monkeypatch) -> None:
    import symptom_detection.rule_cache as rule_mod

    monkeypatch.setattr(rule_mod, "_SOURCE_FOR", None)
    with pytest.raises(TypeError, match="source_for resolver is required"):
        rule_mod._bound_source_for()


def test_missing_kb_hash_for_raises(monkeypatch) -> None:
    import symptom_detection.cache_input_versions as versions_mod

    monkeypatch.setattr(versions_mod, "_KB_HASH_FOR", None)
    with pytest.raises(TypeError, match="kb_hash_for resolver is required"):
        versions_mod._bound_kb_hash_for()


def test_app_rule_cache_and_cache_input_versions_are_gone() -> None:
    assert not (SRC_ROOT / "app" / "rule_cache.py").exists()
    assert not (SRC_ROOT / "app" / "cache_input_versions.py").exists()
    assert (SRC_ROOT / "symptom_detection" / "rule_cache.py").is_file()
    assert (SRC_ROOT / "symptom_detection" / "cache_input_versions.py").is_file()
    offenders: list[str] = []
    for path in SRC_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "app.rule_cache" in text or "app.cache_input_versions" in text:
            offenders.append(path.relative_to(SRC_ROOT).as_posix())
    assert offenders == []
