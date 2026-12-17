"""STA-397: moving the pin and the cache helpers must not move a key.

STA-422 added the label.json ``loading`` field to every delineation key, so the
entry keys and cache file names below were recomputed once with it. The es2
stage key and every digest are unchanged.

Literals were captured on master 525201ea, before the move, by calling the
real functions for this fixed input. The same assertions pass there: the pin
module is ``delineation.openecg_pin`` after the move and
``evaluation.openecg_pin`` before it.

Machine-specific readers (installed versions, ONNX bytes, CPU class) are
fixed. The digest, stage key, default cache directory, and cache path are the
real functions. This test asserts paths only. It does not write a cache file.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

# Captured on master 525201ea for the fixed input below.
DIGEST = "fb48ce59ad6dc4e7e39ece77d1b747aeda7d6d93f2e44bf077eeaa26c29f526a"
COMMITTED_PIN_SHA = "ab7b94fb4d75ab92111a2c33609a4a93c1afb936ab1d403fb20543d1ebafde9a"
CACHE_KEY = "dk1:cb708c2ec1265b4e"
CACHE_FILENAME = "ck1_526630285a87a258.pkl"
STAGE_KEY = "ck2:259645fd02c0733cfcc8bd769a079de0d74012e197e27d67636987843fe86c65"
CACHE_DIR_RELATIVE = "data/generated/delineation_cache"
NEUROKIT_DIGEST = "513c032ab676412f971fc71a51e9cd19d247b7db0af36a5d1a7b14fc6f1a4b1b"
NEUROKIT_KEY = "dk1:7f8795224d96cb28"
NEUROKIT_FILENAME = "ck1_58a7a917bd0287ad.pkl"
GROUND_TRUTH_KEY = "dk1:2d98564bde5ec68f"
GROUND_TRUTH_FILENAME = "ck1_a715047db2a30397.pkl"

SIGNAL = "sh1:" + "cd" * 32
# STA-422: a delineation key also carries the label.json loading digest.
# Digest of fs 500 and the 12-lead order below. The es2 STAGE_KEY is unchanged.
LOADING = "ld1:ae4db72cee4a960a"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FIXED_PIN = {
    "source": "https://github.com/vitaldb/openecg",
    "package": "0.11.0",
    "licence": "Apache-2.0",
    "model_sha256": "ab" * 32,
    "resource": "openecg/models/codec_v6_int8.onnx",
    "model_bytes": 64,
    "commit": "sta397-fixed",
    "verified": True,
}
GROUND_TRUTH_BLOCK = {"beats": [{"lead": "II", "r": 100}], "source": "sta397-fixed"}
OPEN_ENTRY_INPUTS = {
    "signal_content": SIGNAL,
    "strategy": "OpenEcg",
    "fiducial_order": "3",
    "beat_policy": "qrs-anchor-1",
    "loading": LOADING,
    "identity_digest": DIGEST,
}
NEUROKIT_INPUTS = {
    "signal_content": SIGNAL,
    "strategy": "NeurokitDwt",
    "fiducial_order": "3",
    "beat_policy": "qrs-anchor-1",
    "loading": LOADING,
    "identity_digest": NEUROKIT_DIGEST,
}
GROUND_TRUTH_INPUTS = {
    "signal_content": SIGNAL,
    "strategy": "ground_truth",
    "fiducial_order": "3",
    "beat_policy": "qrs-anchor-1",
    "loading": LOADING,
    "identity_digest": "6bf4623fb7fe64ee31fc9eb1d1c8f83a3f3e92382c7e61900f6d36f916922284",
    "ground_truth_hash": "gt1:afff1905ed47adc1",
}


def _openecg_pin():
    try:
        from delineation import openecg_pin as mod
    except ImportError:
        from evaluation import openecg_pin as mod
    return mod


def _identity():
    try:
        from delineation import delineator_identity as mod
    except ImportError:
        from evaluation import delineator_identity as mod
    return mod


def _inputs_module():
    """The module whose delineation_inputs save_entry calls.

    After the move that is symptom_detection. On master 525201ea the function
    still lives in evaluation and symptom_detection only holds a private alias.
    """
    from symptom_detection import delineation_cache as runtime

    if hasattr(runtime, "delineation_inputs"):
        return runtime
    from evaluation import delineation_cache as store

    return store


def _fixed_version(name: str) -> str:
    return {"openecg": "0.11.0", "neurokit2": "0.2.13", "scipy": "1.18.0", "numpy": "2.5.1"}.get(name, "")


def _fixed_measured() -> dict[str, object]:
    return {
        "package": "0.11.0",
        "model_sha256": "ab" * 32,
        "model_bytes": 64,
        "resource": "openecg/models/codec_v6_int8.onnx",
    }


def _arm(pin, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pin, "measure_loaded_onnx", _fixed_measured)
    monkeypatch.setattr(pin, "_distribution_version", _fixed_version)
    monkeypatch.setattr(pin, "_ort_version", lambda: "1.31.1")
    monkeypatch.setattr("delineation.cpu_class.cpu_class", lambda: "x86_64+avx2")
    monkeypatch.setattr("delineation.cpu_class.cpu_class_scheme", lambda: "mlas-1.31.1")


def test_delineation_stage_key_digest_and_cache_path_stay_put(monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _openecg_pin()
    identity_mod = _identity()
    store = _inputs_module()
    from ecgpipeline.paths import repo_relative
    from evaluation.setup import ENGINE_REVISIONS, delineation_dependencies, stage_key
    from symptom_detection.delineation_cache import CACHE_DIR, cache_key, disk_path

    _arm(pin, monkeypatch)
    pin.set_pin_override(FIXED_PIN)
    try:
        identity = pin.current_identity("OpenEcg")
        assert identity["digest"] == DIGEST
        assert store.delineation_inputs(SIGNAL, "OpenEcg", loading=LOADING) == OPEN_ENTRY_INPUTS
        assert store.delineation_inputs(SIGNAL, "NeurokitDwt", loading=LOADING) == NEUROKIT_INPUTS
        assert store.delineation_key(SIGNAL, "NeurokitDwt", loading=LOADING) == NEUROKIT_KEY
        assert store.delineation_inputs(SIGNAL, "ground_truth", GROUND_TRUTH_BLOCK, loading=LOADING) == GROUND_TRUTH_INPUTS
        assert store.delineation_key(SIGNAL, "ground_truth", GROUND_TRUTH_BLOCK, loading=LOADING) == GROUND_TRUTH_KEY
        neuro_path = disk_path("uploaded:sta397/fixed", "NeurokitDwt", content_hash=SIGNAL, loading=LOADING)
        ground_path = disk_path(
            "uploaded:sta397/fixed",
            "ground_truth",
            content_hash=SIGNAL,
            loading=LOADING,
            ground_truth_block=GROUND_TRUTH_BLOCK,
        )
    finally:
        pin.set_pin_override(None)

    assert identity["adapter_revision"] == "beat-ir-2"
    assert identity["graph_optimization_level"] == "ORT_ENABLE_BASIC"
    assert identity["thread_count"] == "1"
    assert identity["strategy"] == "OpenEcg"
    assert ENGINE_REVISIONS["delineation_adapter"] == "beat-ir-2"

    committed = pin.load_committed_pin()
    assert identity_mod.pin_sha({
        "source": committed.get("source"),
        "package": committed.get("package"),
        "licence": committed.get("licence"),
        "model_sha256": committed.get("model_sha256"),
        "resource": committed.get("resource"),
    }) == COMMITTED_PIN_SHA

    digest = store.identity_digest_for("OpenEcg", identity["digest"]) if hasattr(store, "identity_digest_for") else None
    if digest is None:
        from symptom_detection.delineation_cache import identity_digest_for

        digest = identity_digest_for("OpenEcg", identity["digest"])
    assert digest == DIGEST
    key, strategy = cache_key(
        "uploaded:sta397/fixed",
        "OpenEcg",
        content_hash=SIGNAL,
        loading=LOADING,
        identity_digest=digest,
    )
    assert strategy == "OpenEcg"
    assert key == CACHE_KEY

    assert repo_relative(CACHE_DIR) == CACHE_DIR_RELATIVE
    default_path = disk_path(
        "uploaded:sta397/fixed",
        "OpenEcg",
        content_hash=SIGNAL,
        loading=LOADING,
        identity_digest=DIGEST,
    )
    assert default_path == CACHE_DIR / CACHE_FILENAME
    assert repo_relative(default_path.parent) == CACHE_DIR_RELATIVE
    assert ":" not in default_path.name
    assert neuro_path == CACHE_DIR / NEUROKIT_FILENAME
    assert repo_relative(neuro_path.parent) == CACHE_DIR_RELATIVE
    assert ground_path == CACHE_DIR / GROUND_TRUTH_FILENAME
    assert repo_relative(ground_path.parent) == CACHE_DIR_RELATIVE

    stage = stage_key(delineation_dependencies(
        waveform_digest=SIGNAL,
        fs=500,
        lead_order=LEADS,
        units="mV",
        window_policy="full",
        strategy="OpenEcg",
        package_version="0.11.0",
        adapter_revision=ENGINE_REVISIONS["delineation_adapter"],
        model_checksum="ab" * 32,
        identity_digest=digest,
    ))
    assert stage == STAGE_KEY


def test_engine_revisions_follow_update_setdefault_patch_pop_and_del() -> None:
    identity_mod = _identity()
    if not hasattr(identity_mod, "set_delineation_adapter_revision"):
        pytest.skip("adapter write-through lives with the moved identity")
    from evaluation.setup import ENGINE_REVISIONS

    def adapter() -> str:
        return identity_mod.DELINEATION_ADAPTER_REVISION

    assert adapter() == "beat-ir-2"
    assert ENGINE_REVISIONS["delineation_adapter"] == "beat-ir-2"
    try:
        ENGINE_REVISIONS.update({"delineation_adapter": "beat-ir-9"})
        assert ENGINE_REVISIONS["delineation_adapter"] == "beat-ir-9"
        assert adapter() == "beat-ir-9"
        assert ENGINE_REVISIONS.setdefault("delineation_adapter", "beat-ir-1") == "beat-ir-9"
        assert adapter() == "beat-ir-9"

        with patch.dict(ENGINE_REVISIONS, {"delineation_adapter": "beat-ir-4"}):
            assert ENGINE_REVISIONS["delineation_adapter"] == "beat-ir-4"
            assert adapter() == "beat-ir-4"
        assert ENGINE_REVISIONS["delineation_adapter"] == "beat-ir-9"
        assert adapter() == "beat-ir-9"

        removed = ENGINE_REVISIONS.pop("delineation_adapter")
        assert removed == "beat-ir-9"
        assert "delineation_adapter" not in ENGINE_REVISIONS
        assert adapter() == ""
        ENGINE_REVISIONS.setdefault("delineation_adapter", "beat-ir-2")
        assert ENGINE_REVISIONS["delineation_adapter"] == "beat-ir-2"
        assert adapter() == "beat-ir-2"

        del ENGINE_REVISIONS["delineation_adapter"]
        assert "delineation_adapter" not in ENGINE_REVISIONS
        assert adapter() == ""
    finally:
        ENGINE_REVISIONS["delineation_adapter"] = "beat-ir-2"
