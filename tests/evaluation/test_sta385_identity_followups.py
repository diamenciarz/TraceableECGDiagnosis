"""STA-385 follow-ups: per-strategy identity, stage key, and CPU-class caveats.

The six-setup test in test_sta377_378_rereview.py is the integration proof that
a ground-truth setup from put_setup and one from confirm_experiment still share
the delineation stage after the identity digest joins the stage key.
"""

from __future__ import annotations

import argparse
import io
import pickle
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest


def test_filled_ground_truth_block_matches_an_empty_legacy_block() -> None:
    """N5 and N7. A filled ground-truth block and an empty one share one digest."""
    from delineation.delineator_identity import delineator_identity
    from evaluation.setup import delineation_dependencies, stage_key

    filled = {
        "strategy": "GroundTruthLudb",
        "package_version": "beat-ir-2",
        "adapter_revision": "beat-ir-2",
        "model_sha256": "abc",
        "pin_sha": "def",
        "onnxruntime_version": "1.31.1",
        "graph_optimization_level": "ORT_DISABLE_ALL",
        "thread_count": "1",
        "cpu_class": "x86_64+avx512-vnni",
        "cpu_class_scheme": "mlas-1.21",
        "neurokit2_version": "0.2.13",
        "scipy_version": "1.11.0",
        "numpy_version": "2.0.0",
    }
    empty = {
        "strategy": "GroundTruthLudb",
        "package_version": "beat-ir-2",
        "adapter_revision": "beat-ir-2",
    }
    blank = dict(filled)
    for name in (
        "model_sha256",
        "pin_sha",
        "onnxruntime_version",
        "graph_optimization_level",
        "thread_count",
        "cpu_class",
        "cpu_class_scheme",
        "neurokit2_version",
        "scipy_version",
        "numpy_version",
    ):
        blank[name] = ""
    filled_id = delineator_identity(filled)
    empty_id = delineator_identity(empty)
    assert set(filled_id) == {"strategy", "package_version", "adapter_revision", "digest"}
    assert filled_id["digest"] == empty_id["digest"] == delineator_identity(blank)["digest"]
    shared = dict(
        waveform_digest="wave",
        fs=500,
        lead_order=["II"],
        units="mV",
        window_policy="native",
        strategy="GroundTruthLudb",
        package_version="beat-ir-2",
        adapter_revision="beat-ir-2",
    )
    assert stage_key(delineation_dependencies(**shared, identity_digest=filled_id["digest"])) == stage_key(
        delineation_dependencies(**shared, identity_digest=empty_id["digest"])
    )


def test_neurokit_digest_keeps_numpy_and_drops_ort() -> None:
    """N7. NeuroKit depends on neurokit2, scipy, and numpy, not on ORT or CPU class."""
    from delineation.delineator_identity import delineator_identity, dependency_fields
    from delineation.openecg_pin import current_identity, manifest_delineator, set_pin_override

    set_pin_override(None)
    ident = delineator_identity(manifest_delineator("NeurokitProminence"))
    assert dependency_fields("NeurokitProminence") == (
        "strategy",
        "package_version",
        "adapter_revision",
        "neurokit2_version",
        "scipy_version",
        "numpy_version",
    )
    assert ident["numpy_version"]
    assert ident["neurokit2_version"]
    assert ident["scipy_version"]
    assert "cpu_class" not in ident
    assert "onnxruntime_version" not in ident
    openecg = current_identity("OpenEcg")
    assert openecg["onnxruntime_version"]
    assert openecg["cpu_class"]
    assert openecg["cpu_class_scheme"]
    assert "numpy_version" not in openecg


def test_openecg_ort_change_misses_and_recomputes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """N5. A different onnxruntime version misses the delineation stage instead of raising."""
    from app.evaluation_job import put_setup
    from app.experiment_run import ExperimentRunError, confirm_experiment, run_record
    from delineation.delineator_identity import delineator_identity
    from evaluation.splits import save_split
    import ecgpipeline.paths as paths
    from tests.evaluation.test_sta375_foundation import LEADS, _agents, _graph, _isolate, _write_record

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text="Age is 70 years.")
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    first = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator=None,
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[signal_id],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    changed = dict(first["delineator"])
    changed["onnxruntime_version"] = "9.9.9"
    root = paths.GENERATED_ROOT / "evaluation_setups"
    second = confirm_experiment(
        root,
        actual_kb_hash=first["kb_hash"],
        kb_locator=first["kb_locator"],
        dataset_namespace=first["dataset_namespace"],
        import_fingerprint=first["import_fingerprint"],
        split_id=first["split_id"],
        split_fingerprint=first["split_fingerprint"],
        cohort_record_ids=list(first["cohort_record_ids"]),
        delineator=changed,
        agents=first["agents"],
        mode=first["mode"],
        preclose=first["preclose"],
        execution_profile=first["execution_profile"],
        transport=first.get("transport"),
        captured_config=first.get("captured_config"),
    )
    assert delineator_identity(first)["digest"] != delineator_identity(second)["digest"]
    calls = {"n": 0}
    current: dict = {}

    def produce(**_kwargs):
        calls["n"] += 1
        manifest = current["manifest"]
        pin = manifest["delineator"].get("provenance") or {}
        return {
            "status": "complete",
            "strategy": "OpenEcg",
            "used_strategy": "OpenEcg",
            "provenance": dict(pin),
            "delineator_identity": delineator_identity(manifest),
        }

    def once(manifest: dict) -> dict:
        current["manifest"] = manifest
        try:
            return run_record(
                root,
                manifest,
                dataset_namespace="synth",
                record_id=signal_id,
                actual_kb_hash=str(manifest["kb_hash"]),
                waveform_digest="wave-385-ort",
                fs=500,
                lead_order=list(LEADS),
                produce_delineation=produce,
                requested_stages=["delineation"],
                labels_digest="lb1:test",
            )
        except ExperimentRunError as exc:
            pytest.fail(f"ORT change raised instead of recomputing: {exc}")

    fresh = once(first)
    shifted = once(second)
    assert calls["n"] == 2
    assert fresh["status"] == "complete"
    assert shifted["status"] == "complete"
    assert fresh["result"]["stages"]["delineation"]["cache_hit"] is False
    assert shifted["result"]["stages"]["delineation"]["cache_hit"] is False


def test_cli_confirm_prints_model_sha_and_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """N11. Confirm prints the setup id, strategy, model sha, digest, and CPU class."""
    from app.evaluation_job import put_setup
    from ecgpipeline.cli_eval import cmd_evaluate_confirm
    from delineation.delineator_identity import delineator_identity
    from evaluation.splits import save_split
    from tests.evaluation.test_sta375_foundation import _agents, _graph, _isolate, _write_record

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text="Age is 70 years.")
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator=None,
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[signal_id],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    resolved = delineator_identity(manifest)
    monkeypatch.setattr("app.evaluation_job.put_setup", lambda *_args, **_kwargs: manifest)
    args = argparse.Namespace(
        kb="demo.graphml",
        delineator=None,
        reasoning=False,
        preclose="off",
        dataset="synth",
        record=[signal_id],
        patient_version="V2",
        patient_model="frozen-map",
        reasoning_version="V9",
        reasoning_model="frozen-reason",
        judge_model="frozen-judge",
        profile="standard",
        split_id=saved["version"],
        split_fingerprint=manifest["split_fingerprint"],
        json=False,
    )
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert cmd_evaluate_confirm(args) == 0
    text = buffer.getvalue().strip()
    assert resolved["model_sha256"]
    assert text == " ".join((
        str(manifest["setup_id"]),
        resolved["strategy"],
        resolved["model_sha256"],
        resolved["digest"],
        resolved["cpu_class"],
    ))


def test_recorded_reader_does_not_insert_on_a_miss_and_reloads_after_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N16. A lookup miss leaves CACHE alone, and an evicted no-QRS entry reloads from disk."""
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.delineation_cache import (
        CACHE,
        NotRecorded,
        SignalDelineationCache,
        clear_cache,
        get_cache,
        recorded_delineation,
        save_cache,
    )

    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path)
    clear_cache()
    signal = "uploaded:sta385/evict"
    digest = "digest-385-nqrs"
    before = set(CACHE)
    missing = recorded_delineation({
        "signal_id": signal,
        "delineation_strategy": "OpenEcg",
        "delineator_identity_digest": digest,
    })
    assert isinstance(missing, NotRecorded)
    assert set(CACHE) == before
    entry = SignalDelineationCache(n_samples=12, no_qrs_ranges=[(0, 12)], identity_digest=digest)
    save_cache(signal, "OpenEcg", entry, identity_digest=digest)
    clear_cache()
    found = recorded_delineation({
        "signal_id": signal,
        "strategy": "NeurokitProminence",
        "delineation_strategy": "OpenEcg",
        "delineator_identity_digest": digest,
    })
    assert not isinstance(found, NotRecorded)
    assert list(found.no_qrs_ranges) == [(0, 12)]
    bare = recorded_delineation({
        "signal_id": signal,
        "strategy": "OpenEcg",
        "delineator_identity_digest": digest,
    })
    assert isinstance(bare, NotRecorded)
    held = get_cache(signal, "OpenEcg", identity_digest=digest, n_samples=12)
    held.beats = [HeartbeatRecord(beat_id=0, boundary=BeatBoundary(0, 12), leads={"II": {"R_peaks": 4}})]
    held.covered_ranges = [(0, 12)]
    again = recorded_delineation({
        "signal_id": signal,
        "delineation_strategy": "OpenEcg",
        "delineator_identity_digest": digest,
    })
    assert again is held


def test_recorded_fields_ignore_a_bare_strategy() -> None:
    """N17. A case ``strategy`` key is not a delineation strategy."""
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.delineation_cache import (
        NotRecorded,
        _recorded_fields,
        clear_cache,
        get_cache,
        recorded_delineation,
    )

    clear_cache()
    signal = "uploaded:sta385/bare"
    digest = "digest-385-bare"
    entry = get_cache(signal, "OpenEcg", identity_digest=digest, n_samples=8)
    entry.beats = [HeartbeatRecord(beat_id=0, boundary=BeatBoundary(0, 8), leads={"II": {"R_peaks": 3}})]
    entry.covered_ranges = [(0, 8)]
    entry.identity_digest = digest
    case = {"signal_id": signal, "strategy": "OpenEcg", "delineator_identity_digest": digest}
    assert _recorded_fields(case) == (signal, "", digest)
    assert isinstance(recorded_delineation(case), NotRecorded)
    found = recorded_delineation({
        "signal_id": signal,
        "strategy": "NeurokitDwt",
        "delineation_strategy": "OpenEcg",
        "delineator_identity_digest": digest,
    })
    assert found is entry


def test_rule_cache_hit_resaves_a_legacy_pickle_under_the_resolved_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N19. A hit fills an empty stored digest so the next save stays on that key."""
    import app.cache_resolve  # noqa: F401
    from ecgpipeline.atomic_io import write_pickle_atomic
    from symptom_detection.rule_cache import RULE_MEM, get_rule_cache, save_rule_cache

    monkeypatch.setattr("symptom_detection.rule_cache.CACHE_DIR", tmp_path)
    RULE_MEM.clear()
    digest = "n19-resolved"
    signal = "uploaded:sta385/rules"
    entry = get_rule_cache(signal, "kb.graphml", 1.0, None, "OpenEcg", identity_digest=digest)
    entry.store.store(0, {"hr": 1}, 0, 10, [4])
    save_rule_cache(signal, "kb", entry)
    files = list(tmp_path.rglob("*.pkl"))
    assert len(files) == 1
    payload = pickle.loads(files[0].read_bytes())
    payload["identity_digest"] = ""
    write_pickle_atomic(files[0], payload)
    RULE_MEM.clear()
    hit = get_rule_cache(signal, "kb.graphml", 1.0, None, "OpenEcg", identity_digest=digest)
    assert hit.store.lookup(0)["rules"] == {"hr": 1}
    assert hit.identity_digest == digest
    hit.store.store(1, {"hr": 2}, 10, 20, [14])
    save_rule_cache(signal, "kb", hit)
    files_after = list(tmp_path.rglob("*.pkl"))
    assert files_after == files
    restored = pickle.loads(files_after[0].read_bytes())
    assert restored["identity_digest"] == digest
    assert "1" in restored["snapshots"] or 1 in restored["snapshots"]
    RULE_MEM.clear()
    again = get_rule_cache(signal, "kb.graphml", 1.0, None, "OpenEcg", identity_digest=digest)
    assert again.store.lookup(1)["rules"] == {"hr": 2}


def test_avx2_reads_real_vnni_or_marks_the_bit_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """N22. Leaf 7 subleaf 1 distinguishes AVX-VNNI from saturating AVX2. An unread bit is a caveat."""
    import platform

    from delineation.cpu_class import _cpuid, avx_vnni_from_eax, class_from_dispatch, cpu_class
    from delineation.delineator_identity import cpu_class_is_unknown, identity_caveats, identity_refusal
    from delineation.openecg_pin import current_identity, set_pin_override

    avx2 = {"avx2": True, "fma3": True, "avx512f": False, "avx512vnni": False, "amx_int8": False}
    assert class_from_dispatch({**avx2, "avx_vnni": True}) == "x86_64+avx2-vnni"
    assert class_from_dispatch({**avx2, "avx_vnni": False}) == "x86_64+avx2"
    assert class_from_dispatch(dict(avx2)) == "x86_64+avx2+unknown-vnni"
    assert cpu_class_is_unknown("x86_64+avx2+unknown-vnni")

    regs = _cpuid(7, 1)
    assert regs is not None
    monkeypatch.setattr(
        "delineation.cpu_class._numpy_features",
        lambda: dict(avx2),
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr("delineation.cpu_class._windows_api_flags", lambda: {"avx2"})
    label = cpu_class()
    if avx_vnni_from_eax(regs[0]):
        assert label == "x86_64+avx2-vnni"
    else:
        assert label == "x86_64+avx2"

    monkeypatch.setattr("delineation.cpu_class._cpuid", lambda *_args, **_kwargs: None)
    unknown = cpu_class()
    assert unknown == "x86_64+avx2+unknown-vnni"
    set_pin_override(None)
    monkeypatch.setattr("delineation.cpu_class.cpu_class", lambda: unknown)
    left = current_identity("OpenEcg")
    right = dict(left)
    assert identity_refusal(left, right) is None
    assert identity_caveats(left, right) == ["cpu_class_unmeasured"]


def test_arm_class_reads_sme_and_sve_or_marks_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """N23. SME and SVE change the class. An unreadable feature line is arm64+neon+unknown."""
    import platform

    from delineation.cpu_class import arm_class_from_features, arm_features_from_cpuinfo, cpu_class
    from delineation.delineator_identity import cpu_class_is_unknown

    text = "processor : 0\nFeatures : fp asimd sve sme2\n"
    assert arm_features_from_cpuinfo(text) == {"sme": True, "sve": True}
    assert arm_class_from_features(arm_features_from_cpuinfo(text)) == "arm64+neon+sme+sve"
    assert arm_class_from_features({"sme": True, "sve": False}) == "arm64+neon+sme"
    assert arm_class_from_features({"sme": False, "sve": True}) == "arm64+neon+sve"
    assert arm_class_from_features({"sme": False, "sve": False}) == "arm64+neon"
    assert arm_class_from_features(None) == "arm64+neon+unknown"

    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("Features : fp asimd sve\n", encoding="utf-8")
    monkeypatch.setattr("delineation.cpu_class.CPUINFO_PATH", cpuinfo)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert cpu_class() == "arm64+neon+sve"
    monkeypatch.setattr("delineation.cpu_class.CPUINFO_PATH", tmp_path / "missing")
    assert cpu_class() == "arm64+neon+unknown"
    assert cpu_class_is_unknown(cpu_class())

    monkeypatch.setattr(sys, "platform", "win32")
    assert cpu_class() == "arm64+neon+unknown"


def test_scheme_follows_pinned_ort_and_legacy_label_matches() -> None:
    """N24. The scheme is mlas-1.31.1. A stored mlas-1.21 label is the same scheme."""
    from delineation.cpu_class import class_from_dispatch, cpu_class_scheme
    from delineation.delineator_identity import delineator_identity, identity_refusal
    from delineation.openecg_pin import current_identity, set_pin_override

    assert cpu_class_scheme() == "mlas-1.31.1"
    folded = {"avx2": True, "fma3": True, "avx512f": True, "avx512vnni": True}
    assert class_from_dispatch({**folded, "amx_int8": True}) == class_from_dispatch(folded) == "x86_64+avx512-vnni"
    set_pin_override(None)
    current = current_identity("OpenEcg")
    assert current["cpu_class_scheme"] == "mlas-1.31.1"
    legacy = dict(current)
    legacy["cpu_class_scheme"] = "mlas-1.21"
    if current["cpu_class"] in {"arm64+neon", "x86_64+avx2"}:
        assert identity_refusal(legacy, current) is not None
    else:
        assert delineator_identity(legacy)["digest"] == current["digest"]
        assert identity_refusal(legacy, current) is None


def test_arm_agreement_reports_an_unmeasured_cpu_class(tmp_path: Path) -> None:
    """N25. compare_selected_arms and the published summary carry cpu_class_unmeasured."""
    from app.evaluation_job import publish_arm_comparison
    from evaluation.arm_agreement import compare_selected_arms
    from delineation.openecg_pin import current_identity, set_pin_override

    set_pin_override(None)
    shared = {
        "dataset_namespace": "ludb",
        "cohort_record_ids": [],
        "import_fingerprint": "fp",
        "split_fingerprint": "sp",
        "kb_hash": "kb",
        "kb_locator": "demo.graphml",
        "mode": "rules_only",
        "agents": {"reasoning": {"version": "V9", "model": "frozen"}},
        "preclose": {"enabled": False},
        "execution_profile": "standard",
    }
    expert = {
        **shared,
        "setup_id": "gt",
        "setup_digest": "d-gt",
        "arm": "GroundTruthLudb",
        "delineator": {
            "strategy": "GroundTruthLudb",
            "package_version": "beat-ir-2",
            "adapter_revision": "beat-ir-2",
        },
    }
    openecg = dict(current_identity("OpenEcg"))
    openecg["cpu_class"] = "x86_64+avx2+unknown-vnni"
    other = {
        **shared,
        "setup_id": "oe",
        "setup_digest": "d-oe",
        "arm": "OpenEcg",
        "delineator": openecg,
    }
    compared = compare_selected_arms(tmp_path, [expert, other])
    assert compared["status"] == "compared"
    assert compared["flags"] == ["cpu_class_unmeasured"]
    assert compared["identity_flags"] == []
    summary = publish_arm_comparison(tmp_path, [expert, other], run_dir=tmp_path / "out")
    assert summary["status"] == "done"
    assert summary["totals"]["flags"] == ["cpu_class_unmeasured"]


# Master 8df181ef hashed every comparison field, with the scheme still named mlas-1.21.
# These are the identity digests that stamp carried into the delineation output.
_MASTER_GT_STAMP = {
    "strategy": "GroundTruthLudb",
    "package_version": "beat-ir-2",
    "model_sha256": "",
    "pin_sha": "",
    "onnxruntime_version": "1.31.1",
    "graph_optimization_level": "",
    "thread_count": "",
    "cpu_class": "x86_64+avx512-vnni",
    "cpu_class_scheme": "mlas-1.21",
    "neurokit2_version": "0.2.13",
    "scipy_version": "1.18.0",
    "adapter_revision": "beat-ir-2",
}
_MASTER_OPENECG_STAMP = {
    "strategy": "OpenEcg",
    "package_version": "0.11.0",
    "model_sha256": "640d2d13fbf71065b38cd999177ec294fafd532d608662f705cfb8c485e951f8",
    "pin_sha": "ab7b94fb4d75ab92111a2c33609a4a93c1afb936ab1d403fb20543d1ebafde9a",
    "onnxruntime_version": "1.31.1",
    "graph_optimization_level": "ORT_ENABLE_BASIC",
    "thread_count": "1",
    "cpu_class": "x86_64+avx512-vnni",
    "cpu_class_scheme": "mlas-1.21",
    "neurokit2_version": "0.2.13",
    "scipy_version": "1.18.0",
    "adapter_revision": "beat-ir-2",
}
_MASTER_GT_DIGEST = "71148c32f7c967f5c85b1ae430004950d5bc720f0ab3a9a633208624e852496e"
_MASTER_OPENECG_DIGEST = "e41236c4d7ea876f2b17fcc837f94b6268041d4541e76fdc5da1867b25d315cd"


def _master_output_digest(fields: dict) -> str:
    """Digest master wrote into the delineation output: every comparison field."""
    from ecgpipeline.portable_paths import full_digest
    from delineation.delineator_identity import COMPARISON_FIELDS

    return full_digest({name: str(fields.get(name) or "") for name in COMPARISON_FIELDS})


def _delineation_output(stamp: dict) -> dict:
    return {
        "beats": [],
        "produced_fiducials": [],
        "lead_status": {},
        "beat_policy": "qrs-anchored-1",
        "delineation_status": "",
        "coverage": [],
        "no_qrs_ranges": [],
        "strategy": stamp["strategy"],
        "used_strategy": stamp["strategy"],
        "fs": 500,
        "lead_order": ["II"],
        "waveform_digest": "wave-golden",
        "package_version": stamp["package_version"],
        "beat_count": 0,
        "signal_id": "dataset:synth/rec1",
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
        "status": "complete",
        "delineator_identity": dict(stamp),
    }


def test_delineation_output_digest_matches_master_golden() -> None:
    """B1. The stamp master stored digests to 71148c32 and e41236c4, and it is not in the stage digest."""
    from delineation.delineator_identity import delineator_identity
    from evaluation.setup import artifact_digest, rules_dependencies, stage_key

    assert _master_output_digest(_MASTER_GT_STAMP) == _MASTER_GT_DIGEST
    assert _master_output_digest(_MASTER_OPENECG_STAMP) == _MASTER_OPENECG_DIGEST
    assert _MASTER_GT_DIGEST.startswith("71148c32")
    assert _MASTER_OPENECG_DIGEST.startswith("e41236c4")

    gt_new = delineator_identity({
        "strategy": "GroundTruthLudb",
        "package_version": "beat-ir-2",
        "adapter_revision": "beat-ir-2",
    })
    oe_new = dict(_MASTER_OPENECG_STAMP)
    oe_new["cpu_class_scheme"] = "mlas-1.31.1"
    oe_new = delineator_identity(oe_new)
    gt_master_out = _delineation_output({**_MASTER_GT_STAMP, "digest": _MASTER_GT_DIGEST})
    gt_new_out = _delineation_output(gt_new)
    oe_master_out = _delineation_output({**_MASTER_OPENECG_STAMP, "digest": _MASTER_OPENECG_DIGEST})
    oe_new_out = _delineation_output(oe_new)
    assert artifact_digest(gt_master_out) == artifact_digest(gt_new_out)
    assert artifact_digest(oe_master_out) == artifact_digest(oe_new_out)
    bare = dict(gt_new_out)
    bare.pop("delineator_identity")
    assert artifact_digest(gt_new_out) == artifact_digest(bare)
    rules = dict(
        mapping_projection_digest="map",
        kb_hash="kb",
        scripts_hash="scripts",
    )
    assert stage_key(rules_dependencies(delineation_output_digest=artifact_digest(gt_master_out), **rules)) == stage_key(
        rules_dependencies(delineation_output_digest=artifact_digest(gt_new_out), **rules)
    )


def test_legacy_m4_does_not_match_a_probed_m1_without_a_caveat() -> None:
    """B2. mlas-1.21 arm64+neon is unread. It does not compare equal to a probed M1."""
    from delineation.delineator_identity import delineator_identity, identity_caveats, identity_refusal

    shared = {
        "strategy": "OpenEcg",
        "package_version": "0.11.0",
        "model_sha256": "a" * 64,
        "pin_sha": "b" * 64,
        "onnxruntime_version": "1.31.1",
        "graph_optimization_level": "ORT_ENABLE_BASIC",
        "thread_count": "1",
        "neurokit2_version": "0.2.13",
        "scipy_version": "1.18.0",
        "adapter_revision": "beat-ir-2",
    }
    old_m4 = {**shared, "cpu_class": "arm64+neon", "cpu_class_scheme": "mlas-1.21"}
    new_m1 = {**shared, "cpu_class": "arm64+neon", "cpu_class_scheme": "mlas-1.31.1"}
    assert delineator_identity(old_m4)["cpu_class"] == "arm64+neon+unknown"
    assert delineator_identity(new_m1)["cpu_class"] == "arm64+neon"
    assert delineator_identity(old_m4)["digest"] != delineator_identity(new_m1)["digest"]
    assert identity_refusal(old_m4, new_m1) is not None
    assert identity_caveats(old_m4, new_m1) == ["cpu_class_unmeasured"]

    old_alder = {**shared, "cpu_class": "x86_64+avx2", "cpu_class_scheme": "mlas-1.21"}
    new_zen = {**shared, "cpu_class": "x86_64+avx2", "cpu_class_scheme": "mlas-1.31.1"}
    assert delineator_identity(old_alder)["cpu_class"] == "x86_64+avx2+unknown-vnni"
    assert delineator_identity(new_zen)["cpu_class"] == "x86_64+avx2"
    assert identity_refusal(old_alder, new_zen) is not None

    kept = {**shared, "cpu_class": "x86_64+avx512-vnni", "cpu_class_scheme": "mlas-1.21"}
    renamed = {**kept, "cpu_class_scheme": "mlas-1.31.1"}
    assert delineator_identity(kept)["digest"] == delineator_identity(renamed)["digest"]
    assert identity_refusal(kept, renamed) is None


def test_avx_vnni_bit_is_the_literal_eax_bit_4() -> None:
    """N22. Bit 4 is AVX-VNNI. Bit 5 is a different feature and must not count."""
    from delineation.cpu_class import avx_vnni_from_eax

    assert avx_vnni_from_eax(1 << 4) is True
    assert avx_vnni_from_eax(1 << 5) is False
    assert avx_vnni_from_eax(0) is False


def test_unknown_strategy_is_not_ground_truth() -> None:
    """An unnamed strategy is not given the ground-truth field set."""
    from delineation.delineator_identity import delineator_identity, dependency_fields

    with pytest.raises(ValueError, match="unknown delineator strategy"):
        dependency_fields("FutureDelineator")
    with pytest.raises(ValueError, match="unknown delineator strategy"):
        delineator_identity({"strategy": "FutureDelineator", "package_version": "1", "adapter_revision": "1"})


def test_windows_cpuid_page_is_read_write_then_execute_and_freed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Windows stub is allocated read-write, protected read-execute, and freed."""
    from delineation.cpu_class import _MEM_RELEASE, _PAGE_EXECUTE_READ, _PAGE_READWRITE, _run_windows_stub

    events: list[tuple] = []

    class Kernel:
        def VirtualAlloc(self, address, size, allocation, protect):
            events.append(("VirtualAlloc", address, int(size), int(protect)))
            return 0x20000

        def VirtualProtect(self, address, size, protect, previous):
            events.append(("VirtualProtect", int(address), int(size), int(protect)))
            return 1

        def VirtualFree(self, address, size, free_type):
            events.append(("VirtualFree", int(address), int(size), int(free_type)))
            return 1

    monkeypatch.setattr("delineation.cpu_class._kernel32", lambda: Kernel())
    monkeypatch.setattr("delineation.cpu_class.ctypes.memmove", lambda *_args, **_kwargs: events.append(("memmove",)))
    seen: dict = {}

    def invoke(address):
        seen["address"] = address
        return (4, 0, 0, 0)

    assert _run_windows_stub(b"\x90\x90", invoke) == (4, 0, 0, 0)
    assert seen["address"] == 0x20000
    assert events[0] == ("VirtualAlloc", None, 4096, _PAGE_READWRITE)
    assert ("memmove",) in events
    assert ("VirtualProtect", 0x20000, 4096, _PAGE_EXECUTE_READ) in events
    assert events[-1] == ("VirtualFree", 0x20000, 0, _MEM_RELEASE)


def test_windows_cpuid_page_is_freed_when_protect_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed VirtualProtect still frees the page and does not run the stub."""
    from delineation.cpu_class import _MEM_RELEASE, _run_windows_stub

    events: list[str] = []

    class Kernel:
        def VirtualAlloc(self, address, size, allocation, protect):
            return 0x30000

        def VirtualProtect(self, address, size, protect, previous):
            events.append("protect")
            return 0

        def VirtualFree(self, address, size, free_type):
            events.append("free")
            assert int(address) == 0x30000
            assert int(free_type) == _MEM_RELEASE
            return 1

    monkeypatch.setattr("delineation.cpu_class._kernel32", lambda: Kernel())
    monkeypatch.setattr("delineation.cpu_class.ctypes.memmove", lambda *_args, **_kwargs: None)

    def invoke(_address):
        events.append("invoke")
        return None

    assert _run_windows_stub(b"\x90", invoke) is None
    assert events == ["protect", "free"]


# Recomputed for the fixture below after STA-413. The delineation file is still
# the one master writes: full_digest of the output, at the key with no identity
# digest. The rules stage key now carries rule_logic_version 2, and the
# reasoning stage key carries that rules key. The judge key stays on the
# reasoning output digest, which this stub does not change.
# The reasoning key moved when labels_digest joined it (STA-395). Recomputed at the combined batch state
# (STA-421/380 logic version, STA-424 rules-engine revision).
_MASTER_GT_REASONING_KEY_FCD615CA = "ck2:571a9c520ccb3228279f729d7117b17c882fdf3f7cda4bcca4d2696febc866ab"
_MASTER_GT_REASONING_KEY = "ck2:e6af74628e4b1b310df8c8af677da40ec903144653abed2e5c791200a55fad3c"
_MASTER_GT_RULES_KEY_FCD615CA = "ck2:08eeaed2dbea1c130309ba08d53baa1c15f1759cedfee1db9256084a66a2b353"
_MASTER_GT_RULES_KEY = "ck2:4ea3edfec8196e012367ab8058e6877c6a4f6b542cd2ea8066fc639a305d35fb"
_MASTER_GT_JUDGE_KEY = "ck2:5ca6e0a7a5f1d11de6ac9ec98a27c146d51f7fb25651b156999f9e1779acd2a7"
_GT_RECORD = "dataset:fixture/gt1"
_GT_STAMP = {
    "strategy": "GroundTruthLudb",
    "package_version": "beat-ir-2",
    "model_sha256": "",
    "pin_sha": "",
    "onnxruntime_version": "1.31.1",
    "graph_optimization_level": "",
    "thread_count": "",
    "cpu_class": "x86_64+avx512-vnni",
    "cpu_class_scheme": "mlas-1.21",
    "neurokit2_version": "0.2.13",
    "scipy_version": "1.18.0",
    "adapter_revision": "beat-ir-2",
    "digest": "71148c32f7c967f5c85b1ae430004950d5bc720f0ab3a9a633208624e852496e",
}


def _gt_agents() -> dict:
    return {
        "patient_values": {"version": "V2", "model": "frozen-map"},
        "reasoning": {"version": "V9", "model": "frozen-reason"},
        "judge": {"version": "v1", "model": "frozen-judge"},
    }


def _gt_output(stamp: dict) -> dict:
    return {
        "beats": [],
        "strategy": "GroundTruthLudb",
        "used_strategy": "GroundTruthLudb",
        "fs": 500,
        "lead_order": ["II"],
        "waveform_digest": "wave-gt-fixture",
        "package_version": "beat-ir-2",
        "beat_count": 0,
        "signal_id": _GT_RECORD,
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
        "status": "complete",
        "delineator_identity": dict(stamp),
    }


def _confirm_gt_fixture(root: Path, *, package_version: str = "beat-ir-2") -> dict:
    from app.experiment_run import confirm_experiment
    from reasoning.preclose import resolve_preclose_config

    delineator = {
        "strategy": "GroundTruthLudb",
        "version": "GroundTruthLudb",
        "package_version": package_version,
        "adapter_revision": "beat-ir-2",
        "model_sha256": "",
        "pin_sha": "",
        "onnxruntime_version": "1.31.1",
        "graph_optimization_level": "",
        "thread_count": "",
        "cpu_class": "x86_64+avx512-vnni",
        "cpu_class_scheme": "mlas-1.21",
        "neurokit2_version": "0.2.13",
        "scipy_version": "1.18.0",
    }
    return confirm_experiment(
        root,
        actual_kb_hash="kb-gt-fixture",
        kb_locator="graphs/demo.graphml",
        dataset_namespace="fixture",
        import_fingerprint="import-gt",
        split_id="split-gt",
        split_fingerprint="split-fp-gt",
        cohort_record_ids=[_GT_RECORD],
        delineator=delineator,
        agents=_gt_agents(),
        mode="reasoning",
        preclose=resolve_preclose_config(
            {"enabled": False, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}
        ),
        git_commit="abc",
    )


def _write_master_delineation(root: Path, output: dict, *, digest: str | None = None) -> Path:
    """Write one delineation stage the way master writes it. Real key, real digest."""
    import json

    from app.experiment_run import _stage_file
    from ecgpipeline.portable_paths import full_digest
    from ecgpipeline.store_writer import write_json
    from evaluation.setup import master_delineation_dependencies, stage_key

    body = json.loads(json.dumps(output))
    key = stage_key(master_delineation_dependencies(
        waveform_digest="wave-gt-fixture",
        fs=500,
        lead_order=["II"],
        units="mV",
        window_policy="native",
        strategy="GroundTruthLudb",
        package_version="beat-ir-2",
        adapter_revision="beat-ir-2",
        model_checksum="",
    ))
    stored = full_digest(body) if digest is None else digest
    path = _stage_file(root, key)
    write_json(path, {"key": key, "output": body, "digest": stored, "status": "complete"})
    return path


def _mapping(**_kwargs):
    return {
        "status": "complete",
        "rules_projection": {"values": {"age": 70}, "unknown": []},
        "rules_projection_digest": "proj-gt-fixture",
        "context_digest": "ctx-gt-fixture",
        "documents": [],
        "digest": "map-gt-fixture",
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
    }


def _rules(**_kwargs):
    return {
        "status": "complete",
        "consumed_patient_values": {"age": 70},
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
    }


def _reasoning(**_kwargs):
    return {"status": "complete", "usage": {"usd": 0.0, "calls": 0, "usd_known": True}}


def _judge(**_kwargs):
    return {"status": "complete", "usage": {"usd": 0.0, "calls": 0, "usd_known": True}}


def _run_gt(root: Path, manifest: dict, produce) -> dict:
    from app.experiment_run import run_record

    return run_record(
        root,
        manifest,
        dataset_namespace="fixture",
        record_id=_GT_RECORD,
        actual_kb_hash="kb-gt-fixture",
        waveform_digest="wave-gt-fixture",
        fs=500,
        lead_order=["II"],
        produce_delineation=produce,
        produce_mapping=_mapping,
        produce_rules=_rules,
        produce_reasoning=_reasoning,
        produce_judge=_judge,
        scripts_hash="scripts-gt-fixture",
        requested_stages=["delineation", "mapping", "rules", "reasoning", "judge"],
        labels_digest="lb1:test",
    )


def _snapshot(path: Path) -> tuple[int, bytes]:
    stat = path.stat()
    return stat.st_mtime_ns, path.read_bytes()


def test_legacy_delineation_keeps_masters_reasoning_key(tmp_path: Path) -> None:
    """A new-key miss reads master's delineation file and keeps master's downstream keys."""
    root = tmp_path / "store"
    manifest = _confirm_gt_fixture(root)
    path = _write_master_delineation(root, _gt_output(_GT_STAMP))
    before = _snapshot(path)
    calls = {"n": 0}

    def produce(**_kwargs):
        calls["n"] += 1
        return _gt_output(_GT_STAMP)

    outcome = _run_gt(root, manifest, produce)
    assert outcome["status"] == "complete", (outcome.get("result") or {}).get("failure")
    assert calls["n"] == 0
    assert outcome["result"]["stages"]["delineation"]["cache_hit"] is True
    assert outcome["stage_keys"]["reasoning"] == _MASTER_GT_REASONING_KEY
    assert outcome["stage_keys"]["rules"] == _MASTER_GT_RULES_KEY
    assert outcome["stage_keys"]["judge"] == _MASTER_GT_JUDGE_KEY
    assert _MASTER_GT_REASONING_KEY != _MASTER_GT_REASONING_KEY_FCD615CA
    assert _MASTER_GT_RULES_KEY != _MASTER_GT_RULES_KEY_FCD615CA
    assert _snapshot(path) == before


def test_corrupt_master_delineation_digest_recomputes_and_leaves_the_file(tmp_path: Path) -> None:
    """A full_digest that does not match is a miss. The legacy file is not rewritten."""
    root = tmp_path / "store"
    manifest = _confirm_gt_fixture(root)
    path = _write_master_delineation(root, _gt_output(_GT_STAMP), digest="f" * 64)
    before = _snapshot(path)
    calls = {"n": 0}

    def produce(**_kwargs):
        calls["n"] += 1
        return _gt_output(_GT_STAMP)

    outcome = _run_gt(root, manifest, produce)
    assert outcome["status"] == "complete", (outcome.get("result") or {}).get("failure")
    assert calls["n"] == 1
    assert outcome["result"]["stages"]["delineation"]["cache_hit"] is False
    assert _snapshot(path) == before


def test_master_delineation_identity_refusal_recomputes_and_leaves_the_file(tmp_path: Path) -> None:
    """identity_refusal other than None is a miss. The legacy file is not rewritten."""
    from delineation.delineator_identity import identity_refusal

    root = tmp_path / "store"
    manifest = _confirm_gt_fixture(root)
    stamp = dict(_GT_STAMP)
    stamp["package_version"] = "other-package"
    stamp.pop("digest", None)
    output = _gt_output(stamp)
    assert identity_refusal(output, manifest) is not None
    path = _write_master_delineation(root, output)
    before = _snapshot(path)
    calls = {"n": 0}

    def produce(**_kwargs):
        calls["n"] += 1
        return _gt_output(_GT_STAMP)

    outcome = _run_gt(root, manifest, produce)
    assert outcome["status"] == "complete", (outcome.get("result") or {}).get("failure")
    assert calls["n"] == 1
    assert outcome["result"]["stages"]["delineation"]["cache_hit"] is False
    assert _snapshot(path) == before


def test_legacy_neurokit_comparison_returns_a_typed_refusal() -> None:
    """Two legacy neurokit records are a typed refusal, not a ValueError."""
    from delineation.delineator_identity import DelineatorIdentityMismatch, identity_refusal

    left = {"strategy": "neurokit", "package_version": "0.2.13", "adapter_revision": "beat-ir-2"}
    right = {"strategy": "neurokit", "package_version": "0.2.13", "adapter_revision": "beat-ir-2"}
    refusal = identity_refusal(left, right)
    assert isinstance(refusal, DelineatorIdentityMismatch)
    assert "strategy" in refusal.differing_fields


def test_arm_agreement_flags_legacy_neurokit_stamp_without_value_error() -> None:
    """arm_agreement must not call delineator_identity on a legacy neurokit stamp."""
    from evaluation.arm_agreement import _within_arm_flag
    from delineation.delineator_identity import REFUSAL_TYPE

    spec = {
        "setup_id": "es2-neurokit",
        "arm": "NeurokitDwt",
        "delineator": {
            "strategy": "NeurokitDwt",
            "package_version": "not-installed",
            "adapter_revision": "beat-ir-2",
        },
    }
    payload = {
        "result": {
            "stages": {
                "delineation": {
                    "output": {
                        "status": "complete",
                        "delineator_identity": {
                            "strategy": "neurokit",
                            "package_version": "0.2.13",
                            "adapter_revision": "beat-ir-2",
                        },
                    }
                }
            }
        }
    }
    flag = _within_arm_flag(spec, [payload])
    assert flag is not None
    assert flag["type"] == REFUSAL_TYPE
    assert "strategy" in flag["differing_fields"]


def _master_delineation_stage_path(root: Path) -> Path:
    from app.experiment_run import _stage_file
    from evaluation.setup import master_delineation_dependencies, stage_key

    key = stage_key(master_delineation_dependencies(
        waveform_digest="wave-gt-fixture",
        fs=500,
        lead_order=["II"],
        units="mV",
        window_policy="native",
        strategy="GroundTruthLudb",
        package_version="beat-ir-2",
        adapter_revision="beat-ir-2",
        model_checksum="",
    ))
    return _stage_file(root, key)


def _identity_delineation_stage_path(root: Path, manifest: dict) -> Path:
    from app.experiment_run import _stage_file
    from delineation.delineator_identity import delineator_identity
    from evaluation.setup import delineation_dependencies, stage_key

    ident = delineator_identity(manifest)
    key = stage_key(delineation_dependencies(
        waveform_digest="wave-gt-fixture",
        fs=500,
        lead_order=["II"],
        units="mV",
        window_policy="native",
        strategy="GroundTruthLudb",
        package_version="beat-ir-2",
        adapter_revision="beat-ir-2",
        model_checksum="",
        identity_digest=str(ident.get("digest") or ""),
    ))
    return _stage_file(root, key)


def test_legacy_hit_writes_no_extra_stage_file_and_second_run_reuses(tmp_path: Path) -> None:
    """A validated legacy hit does not publish a new delineation stage file."""
    root = tmp_path / "store"
    manifest = _confirm_gt_fixture(root)
    legacy_path = _write_master_delineation(root, _gt_output(_GT_STAMP))
    assert legacy_path == _master_delineation_stage_path(root)
    identity_path = _identity_delineation_stage_path(root, manifest)
    before = _snapshot(legacy_path)
    calls = {"n": 0}

    def produce(**_kwargs):
        calls["n"] += 1
        return _gt_output(_GT_STAMP)

    first = _run_gt(root, manifest, produce)
    assert first["status"] == "complete"
    assert calls["n"] == 0
    assert _snapshot(legacy_path) == before
    assert not identity_path.is_file()

    second = _run_gt(root, manifest, produce)
    assert second["status"] == "complete"
    assert calls["n"] == 0
    assert second["stage_keys"]["reasoning"] == _MASTER_GT_REASONING_KEY
    assert second["stage_keys"]["rules"] == _MASTER_GT_RULES_KEY
    assert second["stage_keys"]["judge"] == _MASTER_GT_JUDGE_KEY
    assert _snapshot(legacy_path) == before
    assert not identity_path.is_file()


def test_forced_delineation_skips_legacy_file_and_recomputes(tmp_path: Path) -> None:
    """force_stage skips the legacy read path and leaves that file untouched."""
    from app.experiment_run import run_record

    root = tmp_path / "store"
    manifest = _confirm_gt_fixture(root)
    path = _write_master_delineation(root, _gt_output(_GT_STAMP))
    before = _snapshot(path)
    calls = {"n": 0}

    def produce(**_kwargs):
        calls["n"] += 1
        return _gt_output(_GT_STAMP)

    outcome = run_record(
        root,
        manifest,
        dataset_namespace="fixture",
        record_id=_GT_RECORD,
        actual_kb_hash="kb-gt-fixture",
        waveform_digest="wave-gt-fixture",
        fs=500,
        lead_order=["II"],
        produce_delineation=produce,
        produce_mapping=_mapping,
        produce_rules=_rules,
        produce_reasoning=_reasoning,
        produce_judge=_judge,
        scripts_hash="scripts-gt-fixture",
        requested_stages=["delineation", "mapping", "rules", "reasoning", "judge"],
        force_stage="delineation",
        labels_digest="lb1:test",
    )
    assert outcome["status"] == "complete", (outcome.get("result") or {}).get("failure")
    assert calls["n"] == 1
    assert outcome["result"]["stages"]["delineation"]["cache_hit"] is False
    assert _snapshot(path) == before
    assert _identity_delineation_stage_path(root, manifest).is_file()
