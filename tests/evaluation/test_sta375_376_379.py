"""STA-375, STA-376, and STA-379. Real boundaries, one synthetic patient.

These tests use scripted models only. They do not call a paid provider.
"""

from __future__ import annotations

import ast
import multiprocessing
from pathlib import Path

import networkx as nx
import pytest
from langchain_core.messages import AIMessage

from ecgpipeline.portable_paths import (
    PathIdentityError,
    digests_match,
    full_digest,
    path_component,
    record_identity,
    reject_model_path_component,
)
from ecgpipeline.store_writer import SelectionConflict, WriterRefused, exclusive_store, publish_selection
from evaluation.attempt_store import (
    begin_attempt,
    finish_attempt,
    historical_spend,
    load_setup,
    publish_setup,
    selected_attempt,
)
from evaluation.setup import (
    SetupError,
    assert_manifest,
    build_experiment_setup,
    preclose_semantic,
    reasoning_dependencies,
    rules_dependencies,
    stage_key,
)
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.preclose import PrecloseConfigError, apply_preclose, resolve_preclose_config
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState, discard_reasoning_run_state
from tests.reasoning.test_preclose import _beats, _ecg_rule, _preclose, _rbbb_graph

SRC = Path(__file__).resolve().parents[2] / "src"
QUOTE = "Age is 70 years."
TAIL = "Unmatched family note sits past any old character cutoff and must stay citable."


def _agents() -> dict:
    return {
        "patient_values": {"version": "V2", "model": "fake-map"},
        "reasoning": {"version": "V9", "model": "fake-reason"},
        "judge": {"version": "v1", "model": "fake-judge"},
    }


def _preclose_block(enabled: bool = True) -> dict:
    return resolve_preclose_config(
        {"enabled": enabled, "min_beats": 3, "margin_fraction": 0.10, "margin_by_feature": {}}
    )


def _manifest(**overrides):
    body = dict(
        kb_hash="kb-real",
        kb_locator="graphs/demo.graphml",
        label_map_digest="",
        dataset_namespace="synthetic",
        import_fingerprint="import-1",
        split_id="split-1",
        split_fingerprint="split-fp",
        cohort_record_ids=["patient-1"],
        delineator={"strategy": "NeurokitProminence", "version": "prominence", "package_version": "0"},
        agents=_agents(),
        mode="reasoning",
        preclose=_preclose_block(True),
    )
    body.update(overrides)
    return build_experiment_setup(**body)


def _node() -> dict:
    return {
        "node_name": "age",
        "label": "Age",
        "datatype": "number",
        "subject_key": "age",
        "description": "Age in years",
        "unit": "years",
    }


def _hold_lock(path: str, ready: multiprocessing.Event, release: multiprocessing.Event) -> None:
    with exclusive_store(Path(path)):
        ready.set()
        release.wait(5)


def test_paths_do_not_alias_and_reject_prefixes() -> None:
    left = path_component("record", record_identity("synthetic", "a:b"))
    right = path_component("record", record_identity("synthetic", "a/b"))
    assert left != right
    reserved = path_component("CON", record_identity("synthetic", "CON"))
    assert not reserved.split("--")[0].upper().startswith("CON")
    long_name = path_component("x" * 80, record_identity("synthetic", "id"))
    assert len(long_name.split("--", 1)[0]) <= 32
    assert digests_match(full_digest({"a": 1}), full_digest({"a": 1}))
    assert not digests_match(full_digest({"a": 1})[:12], full_digest({"a": 1}))
    with pytest.raises(PathIdentityError):
        reject_model_path_component("openai/gpt-4")


def test_setup_identity_is_full_digest_and_stages_follow_outputs(tmp_path: Path) -> None:
    base = _manifest()
    other = _manifest(agents={**_agents(), "judge": {"version": "v1", "model": "other-judge"}})
    pre_off = _manifest(preclose=_preclose_block(False))
    assert base["setup_id"] != other["setup_id"]
    assert len(base["setup_digest"]) == 64
    assert base["setup_id"] == f"es2-{base['setup_digest']}"
    with pytest.raises(SetupError):
        assert_manifest(base, actual_kb_hash="other-kb")
    short = dict(base)
    short["setup_digest"] = base["setup_digest"][:12]
    with pytest.raises(SetupError):
        assert_manifest(short, actual_kb_hash="kb-real")
    same_rules = rules_dependencies(
        delineation_output_digest="d1",
        mapping_projection_digest="m1",
        kb_hash="kb-real",
        scripts_hash="s1",
    )
    assert stage_key(same_rules) == stage_key(dict(same_rules))
    on_key = stage_key(reasoning_dependencies(
        rules_output_digest="r",
        delineation_output_digest="d",
        mapping_context_digest="c",
        kb_hash="kb-real",
        version="V8",
        model="fake-reason",
        config_digest="cfg",
        preclose=base["preclose"],
        document_bundle_digest="c",
        labels_digest="lb1:test",
    ))
    off_key = stage_key(reasoning_dependencies(
        rules_output_digest="r",
        delineation_output_digest="d",
        mapping_context_digest="c",
        kb_hash="kb-real",
        version="V8",
        model="fake-reason",
        config_digest="cfg",
        preclose=pre_off["preclose"],
        document_bundle_digest="c",
        labels_digest="lb1:test",
    ))
    assert on_key != off_key
    quiet = dict(pre_off["preclose"])
    quiet["margin_fraction"] = 0.5
    assert preclose_semantic(pre_off["preclose"]) == preclose_semantic(quiet)
    stored = publish_setup(tmp_path, base, actual_kb_hash="kb-real")
    assert load_setup(tmp_path, stored["setup_digest"], actual_kb_hash="kb-real")["setup_id"] == stored["setup_id"]
    with pytest.raises(Exception):
        load_setup(tmp_path, stored["setup_digest"][:12], actual_kb_hash="kb-real")


def test_writer_refuses_other_process_and_keeps_failed_spend(tmp_path: Path) -> None:
    manifest = publish_setup(tmp_path, _manifest(), actual_kb_hash="kb-real")
    ready = multiprocessing.Event()
    release = multiprocessing.Event()
    proc = multiprocessing.Process(
        target=_hold_lock,
        args=(str(tmp_path / "writer.lock"), ready, release),
    )
    proc.start()
    assert ready.wait(5)
    with pytest.raises(WriterRefused):
        with exclusive_store(tmp_path / "writer.lock"):
            pass
    release.set()
    proc.join(5)
    assert proc.exitcode == 0
    first = begin_attempt(
        tmp_path, manifest, dataset_namespace="synthetic", record_id="patient-1", actual_kb_hash="kb-real"
    )
    assert selected_attempt(
        tmp_path, manifest["setup_digest"], dataset_namespace="synthetic", record_id="patient-1", actual_kb_hash="kb-real"
    ) is None
    assert Path(first["mapping_work"]).is_dir()
    assert Path(first["reasoning_work"]).is_dir()
    assert Path(first["mapping_work"]) != Path(first["reasoning_work"])
    failed = finish_attempt(
        tmp_path,
        manifest,
        dataset_namespace="synthetic",
        record_id="patient-1",
        attempt_id=first["attempt_id"],
        status="incomplete",
        result={"status": "incomplete"},
        usage={"usd": 0.2, "calls": 1, "usd_known": True},
        select=False,
        actual_kb_hash="kb-real",
    )
    assert failed["selected"] is False
    second = begin_attempt(
        tmp_path, manifest, dataset_namespace="synthetic", record_id="patient-1", actual_kb_hash="kb-real"
    )
    finish_attempt(
        tmp_path,
        manifest,
        dataset_namespace="synthetic",
        record_id="patient-1",
        attempt_id=second["attempt_id"],
        status="complete",
        result={"status": "complete", "answer": 1},
        usage={"usd": 0.3, "calls": 1, "usd_known": True},
        select=True,
        actual_kb_hash="kb-real",
    )
    index = Path(second["record_dir"]) / "index.json"
    with pytest.raises(SelectionConflict):
        with exclusive_store(tmp_path / "writer.lock"):
            publish_selection(index, attempt_id="nope", expected_generation=0, artifact_ready=True)
    selected = selected_attempt(
        tmp_path, manifest["setup_digest"], dataset_namespace="synthetic", record_id="patient-1", actual_kb_hash="kb-real"
    )
    assert selected["attempt_id"] == second["attempt_id"]
    assert selected["record_id"] == "patient-1"
    spend = historical_spend(tmp_path, manifest["setup_digest"])
    assert spend["usd"] == pytest.approx(0.5)
    assert spend["attempts"] == 2
    again = historical_spend(tmp_path, manifest["setup_digest"])
    assert again["usd"] == pytest.approx(0.5)


def test_preclose_block_off_seeds_open_rows_and_keeps_agent_decisions(tmp_path: Path) -> None:
    with pytest.raises(PrecloseConfigError):
        resolve_preclose_config({"enabled": "false"})
    with pytest.raises(PrecloseConfigError):
        resolve_preclose_config({"enabled": True, "margin_fraction": float("nan")})
    graph = _rbbb_graph()
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[80.0, 82.0, 81.0],
        flags=[False, False, False],
        satisfied=False,
    )
    _case, on_rows = _preclose(graph, [rule], beats=_beats(3))
    _case_off, off_rows = _preclose(
        graph,
        [rule],
        beats=_beats(3),
        config={"preclose": {"enabled": False, "min_beats": 3, "margin_fraction": 0.10, "margin_by_feature": {}}},
    )
    assert on_rows["rows"]["Right_Bundle_Branch_Block"]["decided_by"] == "code"
    off = off_rows["rows"]["Right_Bundle_Branch_Block"]
    assert off["status"] == "open"
    assert off["decided_by"] is None
    assert off_rows["items"] == {}
    run = tmp_path / "run"
    state = ReasoningRunState.load(run)
    try:
        from reasoning.case_builder import build_case_store

        case = build_case_store(graph, visualization=[rule], beats=_beats(3))
        with state.write("case") as tx:
            tx.replace(CASE_STORE, case)
        apply_preclose(state, graph=graph, visualization=[rule], config={"preclose": _preclose_block(True)}, case=case)
        ledger = state.read().payload(LEDGER_STORE)
        ledger["rows"]["Right_Bundle_Branch_Block"]["decided_by"] = "agent"
        ledger["rows"]["Right_Bundle_Branch_Block"]["status"] = "present"
        with state.write("agent") as tx:
            tx.replace(LEDGER_STORE, ledger)
        apply_preclose(
            state,
            graph=graph,
            visualization=[rule],
            config={"preclose": _preclose_block(False)},
            case=case,
        )
        kept = state.read().payload(LEDGER_STORE)["rows"]["Right_Bundle_Branch_Block"]
        assert kept["decided_by"] == "agent"
        assert kept["status"] == "present"
    finally:
        discard_reasoning_run_state(run)


def test_mapping_projection_and_old_mapper_are_wired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mapping.paths as mapping_paths
    from app.evaluation_job import compute_rules
    from app.mapping_service import run_patient_mapping, set_artifact_root
    from mapping.cache import MappingExtractionCache
    from mapping.resolution_cache import MappingResolutionCache
    from reasoning.case_reads import freeze_case_reads
    from reasoning.read_tools import read_document

    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    set_artifact_root(tmp_path / "artifacts")
    graph = tmp_path / "graphs"
    graph.mkdir()
    g = nx.DiGraph()
    g.add_node("age", type="Patient", datatype="number", Name="Age")
    nx.write_graphml(g, graph / "demo.graphml")
    docs = [
        {"name": "note", "text": f"{QUOTE} {TAIL}"},
        {"name": "note", "text": "Age is 71 years. Second document with the same name."},
    ]
    monkeypatch.setattr("app.patients.documents_for_signal", lambda *_a, **_k: docs)

    seen: dict = {}

    def _evaluate(**kwargs):
        seen["values"] = dict(kwargs.get("patient_values") or {})
        seen["mode"] = kwargs.get("patient_values_mode")
        return {"status": "complete", "diagnosis_ranking": [], "patient_values": seen["values"]}

    monkeypatch.setattr("app.signal_service.evaluate_signal_against_graph", _evaluate)
    node = _node()
    worker = ScriptedChatModel(
        responses=[
            ai_tool_call("read_document", {"doc": "note", "page": 1}, call_id="r"),
            ai_tool_call(
                "submit_value",
                {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]},
                call_id="s",
            ),
            ai_stop("done"),
        ]
    )
    calls = {"n": 0}

    def factory(spec: dict) -> ScriptedChatModel:
        calls["n"] += 1
        if spec.get("name") == "lead":
            raise AssertionError("agreement must not call the lead")
        return worker

    from app.evaluation_cost import job_budget

    with job_budget(1.0, run_path=tmp_path / "budget-map"):
        artifact = run_patient_mapping(
        docs[:1],
        [node],
        model="fake-map",
        signal_id="patient-1",
        publish=False,
        llm_factory=factory,
        run_root=tmp_path / "work",
        cache=MappingExtractionCache(tmp_path / "extract"),
            resolution_cache=MappingResolutionCache(tmp_path / "resolve"),
        )
    assert artifact["status"] == "complete"
    assert artifact["lead_invoked"] is False
    assert artifact["rules_projection"]["values"]["age"] == 70
    frozen = freeze_case_reads({"candidates": []}, nx.DiGraph(), documents=artifact["documents"])
    stored_docs = frozen["documents"]
    assert len(stored_docs) == 1
    text = read_document({"reads": {"documents": stored_docs}}, next(iter(stored_docs)))
    assert TAIL in text
    duplicate = freeze_case_reads({"candidates": []}, nx.DiGraph(), documents=docs)
    assert len(duplicate["documents"]) == 2
    names = [row["name"] for row in duplicate["documents"].values()]
    assert names.count("note") == 2

    conflict_docs = [
        {"name": "a", "text": QUOTE},
        {"name": "b", "text": "Age is 71 years."},
    ]
    def conflict_factory(spec: dict) -> ScriptedChatModel:
        if spec.get("name") == "lead":
            return ScriptedChatModel(responses=[
                ai_tool_call(
                    "resolve_conflict",
                    {
                        "node": "age",
                        "chosen": 71,
                        "candidates": [
                            {"value": 70, "quotes": [QUOTE]},
                            {"value": 71, "quotes": ["Age is 71 years."]},
                        ],
                        "reason": "later document",
                    },
                    call_id="c",
                ),
                ai_tool_call("finish", {}, call_id="f"),
                ai_stop("done"),
            ])
        if spec.get("name") == "b":
            return ScriptedChatModel(responses=[
                ai_tool_call("read_document", {"doc": "b", "page": 1}, call_id="r2"),
                ai_tool_call(
                    "submit_value",
                    {"node": "age", "value": 71, "polarity": "asserted", "quotes": ["Age is 71 years."]},
                    call_id="s2",
                ),
                ai_stop("done"),
            ])
        return ScriptedChatModel(responses=[
            ai_tool_call("read_document", {"doc": "a", "page": 1}, call_id="r1"),
            ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s1"),
            ai_stop("done"),
        ])

    with job_budget(1.0, run_path=tmp_path / "budget-conflict"):
        conflict = run_patient_mapping(
        conflict_docs,
        [node],
        model="fake-map",
        signal_id="patient-1",
        publish=False,
        llm_factory=conflict_factory,
        run_root=tmp_path / "conflict",
        cache=MappingExtractionCache(tmp_path / "extract-2"),
            resolution_cache=MappingResolutionCache(tmp_path / "resolve-2"),
        )
    assert conflict["lead_invoked"] is True
    assert conflict["rules_projection"]["values"]["age"] == 71
    monkeypatch.setattr("app.patients.documents_for_signal", lambda *_a, **_k: conflict_docs)
    payload = compute_rules(
        kb="demo.graphml",
        signal_id="patient-1",
        graph_root=graph,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        strategy="NeurokitProminence",
        setup=_manifest(),
        llm_factory=conflict_factory,
        mapping_work=tmp_path / "map-work",
        mapping_artifact=conflict,
    )
    assert seen["mode"] == "exact"
    assert seen["values"]["age"] == 71
    assert payload["patient_values_mode"] == "exact"
    escalated = dict(conflict)
    escalated["rules_projection"] = {
        "policy": "evaluation-lead-v1",
        "revision": "1",
        "values": {},
        "unknown": ["age"],
        "alternatives": {"age": [70, 71]},
    }
    from app.mapping_service import assignment_rows_from_artifact

    rows = assignment_rows_from_artifact([node], escalated)
    assert rows[0]["value"] is None

    def boom(_spec: dict) -> AIMessage:
        raise RuntimeError("worker down")

    before = [path.read_text(encoding="utf-8") for path in (tmp_path / "artifacts").rglob("*.json")]
    with job_budget(1.0, run_path=tmp_path / "budget-fail"):
        with pytest.raises(RuntimeError):
            run_patient_mapping(
            [{"name": "fail", "text": "Age is 80 years."}],
            [node],
            model="fake-map-fail",
            publish=False,
            llm_factory=boom,
            cache=MappingExtractionCache(tmp_path / "extract-fail"),
            resolution_cache=MappingResolutionCache(tmp_path / "resolve-fail"),
            force=True,
        )
    after = [path.read_text(encoding="utf-8") for path in (tmp_path / "artifacts").rglob("*.json")]
    assert after == before
    blocked = run_patient_mapping(
        docs[:1],
        [node],
        model="fake-map",
        publish=False,
        execution_profile="free",
        llm_factory=boom,
        force=True,
    )
    assert blocked["status"] == "blocked"
    assert blocked["reason"] == "mapping required"

    assert SRC.is_dir() and any(SRC.rglob("*.py"))
    offenders = []
    for py in SRC.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node_ast in ast.walk(tree):
            if isinstance(node_ast, ast.Call) and isinstance(node_ast.func, ast.Name):
                if node_ast.func.id == "map_patient_context":
                    offenders.append(str(py))
            if isinstance(node_ast, ast.Name) and node_ast.id == "map_patient_context":
                offenders.append(str(py))
    assert offenders == []


def test_one_patient_replay_reloads_without_providers(tmp_path: Path) -> None:
    from app.experiment_run import confirm_experiment, run_record

    manifest = confirm_experiment(
        tmp_path,
        actual_kb_hash="kb-real",
        kb_locator="graphs/demo.graphml",
        dataset_namespace="synthetic",
        import_fingerprint="import-1",
        split_id="split-1",
        split_fingerprint="split-fp",
        cohort_record_ids=["patient-1"],
        delineator={"strategy": "NeurokitProminence", "version": "prominence", "package_version": "0"},
        agents=_agents(),
        mode="rules_only",
        preclose=_preclose_block(True),
        git_commit="abc",
    )
    calls = {"delineation": 0, "rules": 0}

    def delineation(**_kwargs):
        calls["delineation"] += 1
        return {"status": "complete", "beats": [1], "usage": {"usd": 0.0, "calls": 0, "usd_known": True}}

    def mapping(**kwargs):
        hit = not kwargs.get("force") and calls.get("map")
        calls["map"] = 1
        return {
            "status": "complete",
            "rules_projection": {"values": {"age": 70}, "unknown": []},
            "rules_projection_digest": "proj-1",
            "context_digest": "ctx-1",
            "documents": [{"document_id": "doc-1", "name": "note", "text": "Age is 70 years."}],
            "digest": "map-1",
            "cache_hit": bool(hit),
            "usage": {"usd": 0.0 if hit else 0.4, "calls": 0 if hit else 2, "usd_known": True},
        }

    def rules(**kwargs):
        calls["rules"] += 1
        assert kwargs["selected_delineation"]["beats"] == [1]
        assert kwargs["mapping_artifact"]["rules_projection"]["values"]["age"] == 70
        return {"status": "complete", "consumed_patient_values": {"age": 70}, "usage": {"usd": 0.0, "calls": 0, "usd_known": True}}

    first = run_record(
        tmp_path,
        manifest,
        dataset_namespace="synthetic",
        record_id="patient-1",
        actual_kb_hash="kb-real",
        waveform_digest="wave-1",
        fs=500,
        lead_order=["I", "II"],
        produce_delineation=delineation,
        produce_mapping=mapping,
        produce_rules=rules,
        labels_digest="lb1:test",
    )
    assert first["status"] == "complete"
    assert calls["delineation"] == 1
    assert calls["rules"] == 1
    second = run_record(
        tmp_path,
        manifest,
        dataset_namespace="synthetic",
        record_id="patient-1",
        actual_kb_hash="kb-real",
        waveform_digest="wave-1",
        fs=500,
        lead_order=["I", "II"],
        produce_delineation=delineation,
        produce_mapping=mapping,
        produce_rules=rules,
        labels_digest="lb1:test",
    )
    assert calls["delineation"] == 1
    assert calls["rules"] == 1
    assert second["result"]["stages"]["rules"]["cache_hit"] is True
    assert second["usage"]["usd"] == 0
    forced = run_record(
        tmp_path,
        manifest,
        dataset_namespace="synthetic",
        record_id="patient-1",
        actual_kb_hash="kb-real",
        waveform_digest="wave-1",
        fs=500,
        lead_order=["I", "II"],
        produce_delineation=delineation,
        produce_mapping=lambda **_k: {
            "status": "complete",
            "rules_projection": {"values": {"age": 71}, "unknown": []},
            "rules_projection_digest": "proj-2",
            "context_digest": "ctx-1",
            "documents": [],
            "usage": {"usd": 0.4, "calls": 2, "usd_known": True},
        },
        produce_rules=lambda **_k: {
            "status": "complete",
            "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
        },
        force_stage="rules",
        labels_digest="lb1:test",
    )
    assert forced["stage_keys"]["rules"] != first["stage_keys"]["rules"]
    assert historical_spend(tmp_path, manifest["setup_digest"])["usd"] == pytest.approx(0.8)
    off = confirm_experiment(
        tmp_path,
        actual_kb_hash="kb-real",
        kb_locator="graphs/demo.graphml",
        dataset_namespace="synthetic",
        import_fingerprint="import-1",
        split_id="split-1",
        split_fingerprint="split-fp",
        cohort_record_ids=["patient-1"],
        delineator={"strategy": "NeurokitProminence", "version": "prominence", "package_version": "0"},
        agents=_agents(),
        mode="rules_only",
        preclose=_preclose_block(False),
    )
    before = calls["delineation"]
    run_record(
        tmp_path,
        off,
        dataset_namespace="synthetic",
        record_id="patient-1",
        actual_kb_hash="kb-real",
        waveform_digest="wave-1",
        fs=500,
        lead_order=["I", "II"],
        produce_delineation=delineation,
        produce_mapping=mapping,
        produce_rules=rules,
        labels_digest="lb1:test",
    )
    assert calls["delineation"] == before
