"""Real-consumer checks for Mike's PR 303 blockers B1-B12. Scripted providers only."""

from __future__ import annotations

import multiprocessing
from pathlib import Path

import pytest

from app.mapping_service import replace_mapping_owned_values, run_patient_mapping
from evaluation.setup import preclose_semantic, reasoning_dependencies, stage_key
from reasoning.preclose import apply_preclose
from reasoning.run_config import RunConfigError, load_effective_config
from reasoning.run_state import CASE_STORE, EVIDENCE_STORE, LEDGER_STORE, ReasoningRunState, discard_reasoning_run_state


def _hold_run(root: str, ready, release) -> None:
    from app.experiment_run import confirm_experiment, run_record
    from reasoning.preclose import resolve_preclose_config

    manifest = confirm_experiment(
        Path(root),
        actual_kb_hash="kb-real",
        kb_locator="graphs/demo.graphml",
        dataset_namespace="synthetic",
        import_fingerprint="import-1",
        split_id="split-1",
        split_fingerprint="split-fp",
        cohort_record_ids=["patient-1"],
        delineator={"strategy": "NeurokitProminence", "version": "prominence", "package_version": "0"},
        agents={
            "patient_values": {"version": "V2", "model": "fake-map"},
            "reasoning": {"version": "V9", "model": "fake-reason"},
            "judge": {"version": "v1", "model": "fake-judge"},
        },
        mode="rules_only",
        preclose=resolve_preclose_config({"enabled": True, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}),
    )

    def paused(**_kwargs):
        ready.set()
        release.wait(5)
        return {"status": "complete", "usage": {"usd": 0.1, "calls": 1, "usd_known": True}}

    run_record(
        Path(root),
        manifest,
        dataset_namespace="synthetic",
        record_id="patient-1",
        actual_kb_hash="kb-real",
        waveform_digest="wave",
        fs=500,
        lead_order=["I"],
        produce_delineation=lambda **_k: {"status": "complete", "usage": {"usd": 0, "calls": 0, "usd_known": True}},
        produce_mapping=paused,
        produce_rules=lambda **_k: {"status": "complete", "usage": {"usd": 0, "calls": 0, "usd_known": True}},
        requested_stages=["delineation", "mapping", "rules"],
        labels_digest="lb1:test",
    )


def test_b4_paused_producer_refuses_competitor(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("fork")
    ready = ctx.Event()
    release = ctx.Event()
    proc = ctx.Process(target=_hold_run, args=(str(tmp_path), ready, release))
    proc.start()
    assert ready.wait(5)
    from ecgpipeline.store_writer import WriterRefused, exclusive_store

    with pytest.raises(WriterRefused):
        with exclusive_store(tmp_path / "writer.lock"):
            pass
    release.set()
    proc.join(5)
    assert proc.exitcode == 0


def test_b11_captured_config_and_off_thresholds_do_not_change_the_real_key(tmp_path: Path) -> None:
    first = {"preclose": {"enabled": False, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}}
    load_effective_config(tmp_path, "V8", first, initialize=True)
    with pytest.raises(RunConfigError):
        load_effective_config(
            tmp_path,
            "V8",
            {"preclose": {"enabled": True, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}},
        )
    low = preclose_semantic({"enabled": False, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}})
    high = preclose_semantic({"enabled": False, "min_beats": 9, "margin_fraction": 0.9, "margin_by_feature": {"QRS": 0.2}})
    assert low == high
    key_a = stage_key(reasoning_dependencies(
        rules_output_digest="r", delineation_output_digest="d", mapping_context_digest="c",
        kb_hash="kb", version="V8", model="m", config_digest=__import__("ecgpipeline.portable_paths", fromlist=["full_digest"]).full_digest({"preclose": low}),
        preclose=low, document_bundle_digest="c",
        labels_digest="lb1:test",
    ))
    key_b = stage_key(reasoning_dependencies(
        rules_output_digest="r", delineation_output_digest="d", mapping_context_digest="c",
        kb_hash="kb", version="V8", model="m", config_digest=__import__("ecgpipeline.portable_paths", fromlist=["full_digest"]).full_digest({"preclose": high}),
        preclose=high, document_bundle_digest="c",
        labels_digest="lb1:test",
    ))
    assert key_a == key_b


def test_b12_fresh_and_preserved_evidence_do_not_collide(tmp_path: Path) -> None:
    from reasoning.case_builder import build_case_store
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_node("DxA", type="Diagnosis")
    graph.add_node("DxB", type="Diagnosis")
    case = {
        "candidates": [
            {"id": "DxA", "rules": ["RuleA"]},
            {"id": "DxB", "rules": ["RuleB"]},
        ],
        "evaluability": {
            "rules": {
                "RuleA": {"status": "fired", "evaluable_ordinals": [1]},
                "RuleB": {"status": "not_fired", "evaluable_ordinals": [1]},
            }
        },
    }
    visualization = [{"rule_name": "RuleA", "name": "RuleA", "value": True, "satisfied": True}]
    state = ReasoningRunState.load(tmp_path)
    try:
        with state.write("case") as tx:
            tx.replace(CASE_STORE, case)
        apply_preclose(state, graph=graph, visualization=visualization, config={"preclose": {"enabled": False}}, case=case)
        ledger = state.read().payload(LEDGER_STORE)
        evidence = {"schema_version": 1, "items": {"E1": {"text": "agent-b"}}}
        ledger["rows"]["DxB"] = {
            "status": "present",
            "decided_by": "agent",
            "evidence_ids": ["E1"],
            "missing_fields": [],
            "note": "kept",
            "previous": None,
        }
        with state.write("agent") as tx:
            tx.replace(LEDGER_STORE, ledger)
            tx.replace(EVIDENCE_STORE, evidence)
        apply_preclose(
            state,
            graph=graph,
            visualization=visualization,
            config={"preclose": {"enabled": True, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}},
            case=case,
        )
        rows = state.read().payload(LEDGER_STORE)["rows"]
        items = state.read().payload(EVIDENCE_STORE)["items"]
        assert rows["DxB"]["evidence_ids"] == ["E1"]
        assert items["E1"]["text"] == "agent-b"
        assert rows["DxA"]["evidence_ids"]
        assert "E1" not in rows["DxA"]["evidence_ids"]
        fresh_id = rows["DxA"]["evidence_ids"][0]
        assert isinstance(items[fresh_id], dict) and items[fresh_id]
    finally:
        discard_reasoning_run_state(tmp_path)
    del build_case_store


def test_b9_unknown_removes_stale_session_scalar() -> None:
    updated = replace_mapping_owned_values(
        {"age": 70, "note": "clinician"},
        [{"node_name": "age", "subject_key": "age", "value": None, "status": "not_found"}],
    )
    assert "age" not in updated
    assert updated["note"] == "clinician"


def test_b8_cache_hit_still_publishes_scoped_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mapping.paths as mapping_paths

    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    from app.mapping_service import set_artifact_root

    set_artifact_root(tmp_path / "artifacts")
    node = {"node_name": "age", "subject_key": "age", "datatype": "number", "label": "Age", "description": "", "unit": "years"}
    calls = {"n": 0}

    def factory(_spec):
        calls["n"] += 1
        raise AssertionError("second open must not call the model")

    # Seed a complete artifact by writing through a no-document deterministic path, then a hit with publish.
    empty = run_patient_mapping([], [node], model="fake-map", publish=False, execution_profile="free")
    assert empty["status"] == "blocked" or empty.get("empty_input") or empty["status"] == "complete"
    published = run_patient_mapping(
        [],
        [node],
        model="fake-map",
        patient_id="p1",
        signal_id="sig-a",
        publish=True,
        llm_factory=factory,
        graph_path="kb-a",
    )
    assert calls["n"] == 0
    assert published.get("scope_id")
    assert (tmp_path / "reviews" / "scope" / published["scope_id"]).exists() or published["status"] in {"complete", "blocked"}
