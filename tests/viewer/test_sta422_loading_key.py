"""STA-422: delineation and rule keys carry the label.json fs and channels.

The recording is a real uploaded record (``signal.npy`` + ``label.json``) under
a tmp uploaded root. The ``.npy`` bytes never change in the AC1 cases: only the
label.json fields that tell the loader how to read them do. Real key builders,
real caches and the real ``fill_delineation`` run. The delineator is a stub
(it is the model, not the unit under test).
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.config import settings
from delineation.signal_utils import signal_loading_fields
from ecgpipeline.content_hash import LOADING_NONE, delineation_key_hash, loading_digest
from symptom_detection import delineation_cache as dc
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SIGNAL_ID = "uploaded:demo/rec"
N = 2000
STRATEGY = "NeurokitDwt"


def _label(path: Path, **fields: Any) -> dict[str, Any]:
    base = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"fs": 500, "n_samples": N, "channels": LEADS}
    base.update(fields)
    path.write_text(json.dumps(base) + "\n", encoding="utf-8")
    return base


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    graphs = tmp_path / "graphs"
    for folder in (uploaded, builtin, graphs):
        folder.mkdir()
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delineation")
    monkeypatch.setattr("symptom_detection.rule_cache.CACHE_DIR", tmp_path / "rules")
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", tmp_path / "reasoning")
    monkeypatch.setattr("app.patient_assignment_cache.CACHE_DIR", tmp_path / "assignment")
    folder = uploaded / "demo" / "rec"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(7)
    np.save(folder / SIGNAL_FILENAME, rng.normal(size=(12, N)).astype(np.float64))
    label = folder / LABEL_FILENAME
    _label(label)
    dc.clear_cache()
    yield {"label": label, "npy": folder / SIGNAL_FILENAME, "tmp": tmp_path, "uploaded": uploaded, "builtin": builtin}
    dc.clear_cache()


def _keys(env: dict[str, Any], strategy: str = STRATEGY) -> dict[str, str]:
    """Every key that has to carry the loading fields, built the way the app builds them."""
    from app.cache_resolve import delineation_key_for
    from symptom_detection.rule_cache import _rule_key

    return {
        "cache_key": dc.cache_key(SIGNAL_ID, strategy)[0],
        "delineation_key_for": delineation_key_for(SIGNAL_ID, strategy),
        "rule_key": _rule_key(SIGNAL_ID, "run/Graph.graphml", strategy, "", "values"),
    }


def _reasoning_fields(env: dict[str, Any], strategy: str = STRATEGY) -> dict[str, str]:
    """The V9 reasoning key's delineation and rules fields (real app builder)."""
    from app import reasoning_cache

    graph = env["tmp"] / "graphs" / "Graph.graphml"
    if not graph.is_file():
        graph.write_text(
            '<?xml version="1.0"?><graphml xmlns="http://graphml.graphdrawing.org/xmlns">'
            '<key id="type" for="node" attr.name="type" attr.type="string"/>'
            '<graph edgedefault="directed"><node id="a"><data key="type">Patient</data></node></graph></graphml>',
            encoding="utf-8",
        )
    inputs = reasoning_cache._reasoning_inputs(SIGNAL_ID, str(graph), agent_version="V9", strategy=strategy)
    return {"delineation_key": inputs["delineation_key"], "rules_key": inputs["rules_key"]}


# -- D1: the field reader ---------------------------------------------------


def test_signal_loading_fields_are_fs_and_channels_as_written(tmp_path: Path) -> None:
    path = tmp_path / "label.json"
    path.write_text(json.dumps({"fs": 500.0, "channels": ["II", "I", "V1"]}), encoding="utf-8")
    assert signal_loading_fields(path) == {"fs": 500, "lead_order": ["II", "I", "V1"]}
    path.write_text(json.dumps({"fs": "250", "channels": ["I", 2]}), encoding="utf-8")
    assert signal_loading_fields(path) == {"fs": 250, "lead_order": ["I", "2"]}


@pytest.mark.parametrize("text", ["{not json", "[]", json.dumps({"fs": 500}), json.dumps({"channels": ["I"]}), json.dumps({"fs": "x", "channels": ["I"]})])
def test_unreadable_label_has_no_fields_and_loads_as_none(tmp_path: Path, text: str) -> None:
    path = tmp_path / "label.json"
    path.write_text(text, encoding="utf-8")
    assert signal_loading_fields(path) is None
    assert dc.loading_for_label(path) == LOADING_NONE
    assert dc.loading_for_label(tmp_path / "missing.json") == LOADING_NONE
    assert loading_digest(None) == LOADING_NONE == "ld1:none"


# -- D3: one builder, loading is required -------------------------------------


def test_loading_is_a_required_key_field_everywhere() -> None:
    from evaluation.plan import DELINEATION_INPUT_FIELDS, step_cache_key

    assert "loading" in DELINEATION_INPUT_FIELDS
    assert "loading" in dc.CACHE_INPUTS
    with pytest.raises(TypeError):
        delineation_key_hash("sh1:a", STRATEGY)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        dc.delineation_inputs("sh1:a", STRATEGY)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        dc.delineation_key("sh1:a", STRATEGY)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        step_cache_key("delineation", {"signal_content": "sh1:a", "strategy": STRATEGY})
    with pytest.raises(ValueError):
        delineation_key_hash("sh1:a", STRATEGY, loading="")
    one = delineation_key_hash("sh1:a", STRATEGY, loading="ld1:aa")
    assert one != delineation_key_hash("sh1:a", STRATEGY, loading="ld1:bb")
    # The three assemblies agree: inputs -> key, and the plan-level key.
    inputs = dc.delineation_inputs("sh1:a", STRATEGY, None, "", loading="ld1:aa")
    assert inputs["loading"] == "ld1:aa"
    assert dc.delineation_key("sh1:a", STRATEGY, None, "", loading="ld1:aa") == delineation_key_hash("sh1:a", STRATEGY, loading="ld1:aa")
    assert step_cache_key("delineation", {"signal_content": "sh1:a", "strategy": STRATEGY, "loading": "ld1:aa"}) == delineation_key_hash(
        "sh1:a", STRATEGY, loading="ld1:aa"
    )


# -- AC1: fs change and a V1<->V2 swap move every key, and a real delineation reruns


def test_ac1_fs_change_and_lead_swap_move_every_key(env) -> None:
    before = {**_keys(env), **_reasoning_fields(env)}
    npy_bytes = env["npy"].read_bytes()

    _label(env["label"], fs=250)
    after_fs = {**_keys(env), **_reasoning_fields(env)}
    assert env["npy"].read_bytes() == npy_bytes
    for name, value in before.items():
        assert after_fs[name] != value, name

    _label(env["label"], fs=500)
    assert {**_keys(env), **_reasoning_fields(env)} == before

    swapped = list(LEADS)
    swapped[6], swapped[7] = swapped[7], swapped[6]
    _label(env["label"], channels=swapped)
    after_swap = {**_keys(env), **_reasoning_fields(env)}
    for name, value in before.items():
        assert after_swap[name] != value, name
    assert after_swap != after_fs


def _delineate(env, counter: dict[str, int]) -> None:
    """The app's path: real source, real cache, real ``fill_delineation``."""
    from symptom_detection.signal_eval import fill_delineation, load_signal

    loaded = load_signal(SIGNAL_ID, settings.signal_root_resolved, settings.uploaded_signal_root_resolved)
    fs = int(loaded.sampling_rate)
    n = len(next(iter(loaded.signal.values())))
    mtime = env["npy"].stat().st_mtime
    cache = dc.get_cache(SIGNAL_ID, STRATEGY, mtime, n)

    class Stub:
        def delineate(self, signal: Any):
            counter["calls"] += 1
            beat = HeartbeatRecord(beat_id=0, boundary=BeatBoundary(0, 40), leads={"II": {"R_peaks": 20}})
            return {"metadata": {}}, [beat]

    fill_delineation(
        cache=cache,
        delineator=Stub(),
        selected_strategy=STRATEGY,
        loaded_signal=loaded,
        full_channels={name: np.asarray(loaded.signal[name]) for name in loaded.signal},
        start=0,
        end=n,
        n_samples=n,
        fs=fs,
        source_path=env["npy"],
        signal_id=SIGNAL_ID,
    )


def test_ac1_a_real_fill_delineation_reruns_after_a_loading_edit(env) -> None:
    counter = {"calls": 0}
    _delineate(env, counter)
    first = counter["calls"]
    assert first >= 1
    dc.CACHE.clear()
    _delineate(env, counter)
    assert counter["calls"] == first  # same loading: served from the disk entry
    dc.CACHE.clear()
    _label(env["label"], fs=250)
    _delineate(env, counter)
    assert counter["calls"] > first  # new loading: a new key, so it delineates again
    assert len(list((env["tmp"] / "delineation").glob("*.pkl"))) == 2


# -- AC2 / AC3 ----------------------------------------------------------------


def test_ac2_other_label_edits_keep_every_key(env) -> None:
    before = {**_keys(env), **_reasoning_fields(env)}
    _label(env["label"], n_samples=N, diagnoses=[{"name": "x"}], age=70, extra={"a": 1})
    assert {**_keys(env), **_reasoning_fields(env)} == before


def test_ac2_a_delineation_block_moves_keys_only_under_ground_truth(env) -> None:
    plain = _keys(env)
    gt = _keys(env, "ground_truth")
    _label(env["label"], delineation={"II": {"R_peaks": [10, 20]}})
    assert _keys(env) == plain
    moved = _keys(env, "ground_truth")
    assert moved["cache_key"] != gt["cache_key"]
    assert moved["delineation_key_for"] != gt["delineation_key_for"]


@pytest.mark.parametrize("strategy", ["NeurokitDwt", "NeurokitProminence", "OpenEcg", "ground_truth"])
def test_ac3_delineation_key_for_is_the_cache_key(env, strategy: str) -> None:
    from app.cache_resolve import delineation_key_for

    _label(env["label"], delineation={"II": {"R_peaks": [10, 20]}})
    assert delineation_key_for(SIGNAL_ID, strategy) == dc.cache_key(SIGNAL_ID, strategy)[0]


def test_ac3_one_assembly_in_the_source() -> None:
    import re

    root = Path(__file__).resolve().parents[2] / "src"
    hits = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r'"fiducial_order":\s*FIDUCIAL_ORDER_VERSION', text):
            hits.append(path.relative_to(root).as_posix())
    assert hits == ["ecgpipeline/content_hash.py"], hits


# -- AC4: live growth hits, shrink misses --------------------------------------


def test_ac4_live_growth_hits_and_shrink_misses(env) -> None:
    from symptom_detection.delineation_cache import SignalDelineationCache, get_cache, save_cache

    _label(env["label"], append_only=True)
    entry = SignalDelineationCache(
        covered_ranges=[(0, 100)],
        beats=[HeartbeatRecord(beat_id=0, boundary=BeatBoundary(0, 40), leads={"II": {"R_peaks": 20}})],
        source_mtime=1.0,
        n_samples=100,
    )
    save_cache(SIGNAL_ID, STRATEGY, entry)
    dc.CACHE.clear()
    grown = get_cache(SIGNAL_ID, STRATEGY, 2.0, 150, append_only=True)
    assert grown.beats and grown.n_samples == 150
    dc.CACHE.clear()
    shrunk = get_cache(SIGNAL_ID, STRATEGY, 3.0, 50, append_only=True)
    assert not shrunk.beats


# -- AC6: old entries are never served and are left alone ----------------------


def test_ac6_old_pickles_are_unserved_untouched_and_not_in_the_rekey_dry_run(env, monkeypatch: pytest.MonkeyPatch) -> None:
    from ecgpipeline.content_hash import short_digest, DELINEATION_KEY_PREFIX, FIDUCIAL_ORDER_VERSION, BEAT_POLICY
    from symptom_detection.beat_ir import HeartbeatRecord as HB
    from dataclasses import asdict
    from app import cache_cli

    digest = dc._resolve_content_hash(SIGNAL_ID, "", source_for=None)
    ident = dc.identity_digest_for(STRATEGY, None)
    legacy_payload = {
        "signal_content": digest,
        "strategy": STRATEGY,
        "fiducial_order": FIDUCIAL_ORDER_VERSION,
        "beat_policy": BEAT_POLICY,
    }
    if ident:
        legacy_payload["identity_digest"] = ident
    legacy_key = short_digest(legacy_payload, DELINEATION_KEY_PREFIX)
    path = dc.disk_path_for_key(legacy_key, cache_dir=dc.CACHE_DIR)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "key": legacy_key,
        "source_mtime": 0.0,
        "n_samples": 0,
        "covered_ranges": [(0, N)],
        "beats": [asdict(HB(beat_id=0, boundary=BeatBoundary(0, 40), leads={"II": {"R_peaks": 20}}))],
    }
    path.write_bytes(pickle.dumps(body, protocol=pickle.HIGHEST_PROTOCOL))
    original = path.read_bytes()
    assert dc.cache_key(SIGNAL_ID, STRATEGY)[0] != legacy_key
    assert dc.lookup_cache(SIGNAL_ID, STRATEGY) is None
    assert not dc.get_cache(SIGNAL_ID, STRATEGY, 0.0, 0).beats
    assert path.read_bytes() == original
    monkeypatch.setattr(cache_cli, "SESSION_PATH", env["tmp"] / "session.json")
    plan = cache_cli.plan_rekey()
    assert "delineation" not in json.dumps(plan, default=str).lower()
    assert path.read_bytes() == original


# -- AC7: swap + os.utime still moves the key (no mtime memo) -----------------


def test_ac7_swap_with_restored_mtime_still_moves_the_key(env) -> None:
    before = _keys(env)
    stat = env["label"].stat()
    swapped = list(LEADS)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    _label(env["label"], channels=swapped)
    os.utime(env["label"], ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert env["label"].stat().st_mtime_ns == stat.st_mtime_ns
    after = _keys(env)
    assert after["cache_key"] != before["cache_key"]
    assert after["delineation_key_for"] != before["delineation_key_for"]
    assert after["rule_key"] != before["rule_key"]


# -- AC8 / D5: no readable label is ld1:none, still a working key --------------


def test_ac8_missing_or_bad_label_keys_on_ld1_none(env) -> None:
    good = dc.cache_key(SIGNAL_ID, STRATEGY)[0]
    env["label"].write_text("{broken", encoding="utf-8")
    bad = dc.cache_key(SIGNAL_ID, STRATEGY)[0]
    assert bad != good
    assert bad == dc.delineation_key(
        dc._resolve_content_hash(SIGNAL_ID, "", source_for=None),
        STRATEGY,
        None,
        dc.identity_digest_for(STRATEGY, None),
        loading=LOADING_NONE,
    )
    # An unreadable id still resolves (hash of the id, ld1:none) instead of raising.
    assert dc.cache_key("uploaded:demo/absent", STRATEGY)[0]


# -- es2 identity: same values, same 409 ---------------------------------------


def test_es2_identity_reads_fs_from_the_label_and_still_409s_without_a_recording(env) -> None:
    from fastapi import HTTPException

    from app.evaluation_job import _signal_identity

    _label(env["label"], fs=250.0)
    content, fs, leads = _signal_identity(SIGNAL_ID, settings.signal_root_resolved, settings.uploaded_signal_root_resolved)
    assert fs == 250 and sorted(leads) == sorted(LEADS)
    assert content.startswith("sh1:")
    with pytest.raises(HTTPException) as caught:
        _signal_identity("uploaded:demo/absent", settings.signal_root_resolved, settings.uploaded_signal_root_resolved)
    assert caught.value.status_code == 409


# -- AC5: es2 identity and stage key are byte-identical to fcd615ca ------------

# Captured by running this same fixture (fs written as 500.0, non-standard
# channel order, seeded .npy) on a worktree at fcd615ca.
FCD_DIGEST = "sh1:59538cd923e1195d076bf9ff36854cfd3c83784e31c1bad2bf43e32fd3a4f6fa"
FCD_LEADS = ["V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III", "aVR", "aVL", "aVF"]
FCD_STAGE_KEY = "ck2:284eb6b5cd5edb6f8f0c38e56b51cb5ea7983cc2bfd865aae2fb7dd955238370"


def test_ac5_es2_identity_and_delineation_stage_key_match_fcd615ca(env) -> None:
    from app.evaluation_job import _signal_identity
    from evaluation.setup import delineation_dependencies, stage_key

    odd = ["II", "I", "III", "aVR", "aVL", "aVF", "V2", "V1", "V3", "V4", "V5", "V6"]
    # Same seeded samples as the capture: rebuild the .npy the way it was built.
    np.save(env["npy"], np.random.default_rng(7).normal(size=(12, 2000)).astype(np.float64))
    _label(env["label"], fs=500.0, channels=odd)
    digest, fs, leads = _signal_identity(SIGNAL_ID, settings.signal_root_resolved, settings.uploaded_signal_root_resolved)
    assert (digest, fs, leads) == (FCD_DIGEST, 500, FCD_LEADS)
    key = stage_key(
        delineation_dependencies(
            waveform_digest=digest,
            fs=fs,
            lead_order=leads,
            units="mV",
            window_policy="full",
            strategy="NeurokitDwt",
            package_version="0.2.13",
            adapter_revision="r1",
        )
    )
    assert key == FCD_STAGE_KEY
