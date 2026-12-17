"""Case B item 5a/5b: the headless CLI binds the app layer itself; a scriptless KB has an identity.

5a runs in a fresh interpreter that never imports ``app.main`` and loads no shim: it enters through
``ecgpipeline.cli`` (the ``evaluate`` command family in ``cli_eval``), checks that every named resolver
slot holds the intended callable, then seeds and runs the real reasoning package on the real demo record
``077c-t243`` (real NeuroKit delineation) with only the chat model scripted, up to the report.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO = REPO_ROOT / "data" / "datasets" / "demo"
RECORD = "077c-t243"
SIGNAL_ID = f"dataset:demo/{RECORD}"
GRAPH_SRC = REPO_ROOT / "data" / "graph_building" / "runs" / "run_20261028_175641" / "Graph.graphml"

DRIVER = textwrap.dedent(
    '''
    import json, os, sys
    from pathlib import Path

    sys.path.insert(0, os.environ["CASEB_SRC"])
    out = {}
    import ecgpipeline.cli_eval  # headless entry; imports no app module
    out["app_main_imported_before"] = "app.main" in sys.modules
    out["app_modules_before"] = sorted(m for m in sys.modules if m.startswith("app."))

    # Engine-side stores point into the temp world (these modules are not the app layer).
    import symptom_detection.delineation_cache as delin
    import symptom_detection.rule_cache as rule_cache
    import reasoning.paths as rpaths
    root = Path(os.environ["CASEB_ROOT"])
    delin.CACHE_DIR = root / "delin-cache"
    rule_cache.CACHE_DIR = root / "rule-cache"
    rpaths.REASONING_RUNS_ROOT = root / "reasoning_runs"

    from ecgpipeline import cli
    out["list_rc"] = cli.main(["evaluate", "list", "--json"])
    out["app_main_imported_after"] = "app.main" in sys.modules

    import importlib
    def mod(name):
        return importlib.import_module(name)

    slots = {}
    signal_sources = mod("app.signal_sources")
    signal_service = mod("app.signal_service")
    mapped_context_bind = mod("app.mapped_context_bind")
    app_config = mod("app.config")
    review = mod("mapping.review")
    sig_eval = mod("symptom_detection.signal_eval")
    civ = mod("symptom_detection.cache_input_versions")
    seed = mod("reasoning.seed")
    mapped_context = mod("reasoning.mapped_context")

    direct = {
        "delineation_cache.source_for": (delin._SOURCE_FOR, signal_sources.source_for),
        "rule_cache.source_for": (rule_cache._SOURCE_FOR, signal_sources.source_for),
        "signal_eval.source_for": (sig_eval._SOURCE_FOR, signal_sources.source_for),
        "signal_eval.load_companion_json": (sig_eval._LOAD_COMPANION_JSON, signal_service.load_companion_json),
        "signal_eval.identities_for_signals": (sig_eval._IDENTITIES_FOR_SIGNALS, signal_service.identities_for_signals),
        "signal_eval.cached_patient_values": (sig_eval._CACHED_PATIENT_VALUES, signal_service.cached_patient_values),
        "signal_eval.apply_patient_value_overrides": (
            sig_eval._APPLY_PATIENT_VALUE_OVERRIDES, signal_service.apply_patient_value_overrides),
        "signal_eval.documents_for_signal": (sig_eval._DOCUMENTS_FOR_SIGNAL, signal_service.documents_for_signal),
        "signal_eval.annotations_document_for_signal": (
            sig_eval._ANNOTATIONS_DOCUMENT_FOR_SIGNAL, signal_service.annotations_document_for_signal),
        "signal_eval.attach_patient_value_quotes_to_rules": (
            sig_eval._ATTACH_PATIENT_VALUE_QUOTES_TO_RULES, signal_service.attach_patient_value_quotes_to_rules),
        "versions.drop_job": (civ._DROP_JOB, mod("app.analysis_job").drop_job),
        "seed.settings": (seed._SETTINGS, app_config.settings),
        "seed.unresolved_patient_conflicts": (
            seed._UNRESOLVED_PATIENT_CONFLICTS, review.unresolved_conflicts_from_review),
        "mapped_context.review_payload": (mapped_context._REVIEW_PAYLOAD, mapped_context_bind._review_payload),
        "mapped_context.annotations_document": (
            mapped_context._ANNOTATIONS_DOCUMENT, mapped_context_bind._annotations_document),
        "mapped_context.assignment_cache": (mapped_context._ASSIGNMENT_CACHE, mapped_context_bind._assignment_cache),
    }
    out["direct"] = {name: (got is want and got is not None) for name, (got, want) in direct.items()}

    # Slots that call their target late: point the target at a marker and call the slot.
    late = {
        "seed.validate_graph_path": (seed, "_VALIDATE_GRAPH_PATH", "app.graph_service", "validate_graph_path"),
        "seed.cached_patient_quote_lookup": (
            seed, "_CACHED_PATIENT_QUOTE_LOOKUP", "app.patient_assignment_cache", "cached_patient_quote_lookup"),
        "rule_cache.rule_key_hash": (rule_cache, "_RULE_KEY_HASH", "app.cache_keys", "rule_key_hash"),
        "rule_cache.build_rule_inputs": (rule_cache, "_BUILD_RULE_INPUTS", "app.cache_keys", "build_rule_inputs"),
        "rule_cache.delineation_key_for": (
            rule_cache, "_DELINEATION_KEY_FOR", "app.cache_resolve", "delineation_key_for"),
        "rule_cache.kb_hash_for": (rule_cache, "_KB_HASH_FOR", "app.cache_resolve", "kb_hash_for"),
        "versions.kb_hash_for": (civ, "_KB_HASH_FOR", "app.cache_resolve", "kb_hash_for"),
        "versions.registered_caches": (civ, "_REGISTERED_CACHES", "app.cache_inputs", "registered_caches"),
        "versions.kb_hash_writable": (civ, "_KB_HASH_WRITABLE", "app.kb_identity", "kb_hash_writable"),
        "versions.mark_kb_deleted": (civ, "_MARK_KB_DELETED", "app.kb_identity", "mark_kb_deleted"),
        "versions.stop_reasoning_run": (civ, "_STOP_REASONING_RUN", "app.reasoning_service", "stop_reasoning_run"),
    }
    out["late"] = {}
    for name, (slot_module, slot_attr, target_module, target_name) in late.items():
        slot = getattr(slot_module, slot_attr)
        if slot is None:
            out["late"][name] = False
            continue
        target = mod(target_module)
        real = getattr(target, target_name)
        marker = object()
        setattr(target, target_name, lambda *a, **k: marker)
        try:
            out["late"][name] = slot() is marker
        except Exception as exc:
            out["late"][name] = False
        finally:
            setattr(target, target_name, real)

    # Real seed + real V8 package up to the report; only the chat model is scripted.
    from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
    import app.reasoning_service as reasoning_service
    from app.evaluation_service import _run_v5_reasoning
    dx = "acute_myocardial_infarction"
    script = [
        ai_tool_call("inspect_diagnosis", {"diagnoses": [dx]}, call_id="i1"),
        ai_tool_call("write_report", {"section": "findings", "markdown": "Findings."}, call_id="w1"),
        ai_tool_call("write_report", {"section": "conclusion", "markdown": "[[%s]]." % dx}, call_id="w2"),
        ai_tool_call("submit_report", {}, call_id="s1"),
        ai_stop("Submitted."),
    ]
    calls = []
    class Recording(ScriptedChatModel):
        def _generate(self, messages, *args, **kwargs):
            calls.append(list(messages))
            return super()._generate(messages, *args, **kwargs)
    def factory():
        return Recording(responses=list(script))
    reasoning_service.LLM_FACTORY = factory
    import ecgpipeline.llm_settings as llm_settings
    llm_settings.chat_openai = lambda *a, **k: factory()
    import inspect
    real_load = reasoning_service.load_package_run
    from reasoning.context_tabs import IdleContextTabsModel
    from reasoning.qualifier_eval import IdleQualifierEvalModel
    from reasoning.signal_check import IdleSignalCheckModel
    def load(agent_name):
        fn = real_load(agent_name)
        accepted = inspect.signature(fn).parameters
        def run(*args, **kwargs):
            if "signal_check_llm" in accepted and kwargs.get("signal_check_llm") is None:
                kwargs["signal_check_llm"] = IdleSignalCheckModel()
            if "qualifier_eval_llm" in accepted and kwargs.get("qualifier_eval_llm") is None:
                kwargs["qualifier_eval_llm"] = IdleQualifierEvalModel()
            if "context_tabs_llm" in accepted and kwargs.get("context_tabs_llm") is None:
                kwargs["context_tabs_llm"] = IdleContextTabsModel()
            return fn(*args, **kwargs)
        return run
    reasoning_service.load_package_run = load

    run_dir = root / "eval-run"
    result = _run_v5_reasoning(
        graph_relative_path="kb/Graph.graphml",
        signal_id=os.environ["CASEB_SIGNAL"],
        graph_root=Path(os.environ["CASEB_GRAPH_ROOT"]),
        signal_root=root / "signals",
        uploaded_root=root / "uploaded",
        agent_name="V8",
        origin="evaluation",
        run_dir=run_dir,
        delineation_strategy="NeurokitDwt",
        cost_limit_usd=5.0,
    )
    out["run_dir"] = str(run_dir)
    seen = []
    for call in calls:
        for message in call:
            text = str(getattr(message, "content", "") or "")
            if "Case facts:" in text and "Who reads this" not in text:
                seen.append(text)
    out["lead_case_facts"] = seen[0] if seen else ""
    out["lead_calls"] = len(calls)
    out["result_status"] = str((result.get("log") or {}).get("status") or result.get("status") or "")
    print("CASEB_RESULT " + json.dumps(out))
    '''
)


@pytest.fixture
def headless_world(tmp_path: Path) -> dict[str, Path]:
    datasets = tmp_path / "datasets"
    record = datasets / "demo" / "records" / RECORD
    record.mkdir(parents=True)
    for name in ("signal.npy", "label.json", "context.txt"):
        shutil.copyfile(DEMO / "records" / RECORD / name, record / name)
    shutil.copyfile(DEMO / "dataset.json", datasets / "demo" / "dataset.json")
    (datasets / "demo" / "records.csv").write_text(f"record_id\n{RECORD}\n", encoding="utf-8")
    graph_root = tmp_path / "graphs"
    (graph_root / "kb").mkdir(parents=True)
    shutil.copyfile(GRAPH_SRC, graph_root / "kb" / "Graph.graphml")
    work = tmp_path / "work"
    work.mkdir()
    return {"root": tmp_path, "datasets": datasets, "graph_root": graph_root, "work": work}


def _run_fresh_interpreter(world: dict[str, Path]) -> dict:
    import os

    env = {key: value for key, value in os.environ.items() if key != "OPENROUTER_API_KEY"}
    env.update(
        CASEB_SRC=str(REPO_ROOT / "src"),
        CASEB_ROOT=str(world["root"]),
        CASEB_GRAPH_ROOT=str(world["graph_root"]),
        CASEB_SIGNAL=SIGNAL_ID,
        DATASETS_ROOT=str(world["datasets"]),
        GENERATED_ROOT=str(world["root"] / "generated"),
        GRAPH_ROOT=str(world["graph_root"]),
        SPLITS_ROOT=str(world["root"] / "splits"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", DRIVER],
        cwd=str(world["work"]),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )
    marker = [line for line in proc.stdout.splitlines() if line.startswith("CASEB_RESULT ")]
    assert marker, f"driver failed (rc={proc.returncode})\nSTDERR:\n{proc.stderr[-4000:]}\nSTDOUT:\n{proc.stdout[-2000:]}"
    return json.loads(marker[-1][len("CASEB_RESULT "):])


def test_fresh_interpreter_headless_binds_every_slot_and_reaches_the_report(headless_world: dict[str, Path]) -> None:
    out = _run_fresh_interpreter(headless_world)
    assert out["app_main_imported_before"] is False
    assert out["app_main_imported_after"] is False
    assert out["list_rc"] == 0
    unbound_direct = sorted(name for name, ok in out["direct"].items() if not ok)
    unbound_late = sorted(name for name, ok in out["late"].items() if not ok)
    assert unbound_direct == []
    assert unbound_late == []
    assert out["result_status"] == "completed"
    run_dir = Path(out["run_dir"])
    scope = json.loads((run_dir / "run_scope.json").read_text(encoding="utf-8"))
    assert scope["delineation_stamp"]["signal_id"] == SIGNAL_ID
    assert "Analysable beats in window: 11" in out["lead_case_facts"], out["lead_calls"]
    assert "11 analysable beats in the window" in out["lead_case_facts"]
    report = next(run_dir.rglob("report.md"), None)
    assert report is not None
    text = report.read_text(encoding="utf-8")
    assert "delineation not recorded" not in text


def test_bind_is_last_bind_wins_and_never_raises() -> None:
    from app.app_bind import bind_app_layer
    from symptom_detection import cache_input_versions as civ

    bind_app_layer()
    bind_app_layer()
    assert civ._KB_HASH_FOR is not None
    # replace_run_graph rebinds two slots with fresh lambdas on every save.
    civ.bind_app_layer(kb_hash_for=lambda *a, **k: "first", mark_kb_deleted=lambda *a, **k: None)
    civ.bind_app_layer(kb_hash_for=lambda *a, **k: "second", mark_kb_deleted=lambda *a, **k: None)
    second = civ._KB_HASH_FOR
    assert second("g") == "second"
    bind_app_layer()
    # the later bind is the one in effect: the explicit bind function replaced the test lambda
    assert civ._KB_HASH_FOR is not None and civ._KB_HASH_FOR is not second


def test_no_module_level_binds_remain_in_the_app_layer() -> None:
    import re

    # any unindented call whose name says bind/install/set_source, however it is spelled or prefixed
    pattern = re.compile(r"^(?:[A-Za-z_][\w.]*\.)?_*(?:\w*bind\w*|install|set_\w*source\w*)\(", re.M)
    offenders = []
    for path in (REPO_ROOT / "src" / "app").glob("*.py"):
        if path.name in {"app_bind.py", "main.py"}:  # main.py calls the explicit bind at start-up
            continue
        if pattern.search(path.read_text(encoding="utf-8")):
            offenders.append(path.name)
    assert offenders == []


# ---- 5b: scriptless KB identity -------------------------------------------------------------------


def test_scriptless_kb_has_a_defined_identity_and_differs_from_a_scripted_kb(tmp_path: Path) -> None:
    import hashlib

    from app.kb_identity import scripts_hash_for_graph
    from symptom_detection.ecg_scripts import NO_SCRIPTS_HASH

    assert NO_SCRIPTS_HASH == hashlib.sha256(b"").hexdigest()
    scriptless = tmp_path / "scriptless"
    scriptless.mkdir()
    shutil.copyfile(GRAPH_SRC, scriptless / "Graph.graphml")
    scripted = tmp_path / "scripted"
    (scripted / "ecg_features").mkdir(parents=True)
    shutil.copyfile(GRAPH_SRC, scripted / "Graph.graphml")
    (scripted / "ecg_features" / "age.py").write_text("VALUE = 1\n", encoding="utf-8")
    empty_dir = tmp_path / "empty_dir"
    (empty_dir / "ecg_features").mkdir(parents=True)
    shutil.copyfile(GRAPH_SRC, empty_dir / "Graph.graphml")

    plain = scripts_hash_for_graph(scriptless / "Graph.graphml")
    with_scripts = scripts_hash_for_graph(scripted / "Graph.graphml")
    assert plain == NO_SCRIPTS_HASH
    assert scripts_hash_for_graph(empty_dir / "Graph.graphml") == NO_SCRIPTS_HASH
    assert with_scripts and with_scripts != plain


def test_scriptless_identity_keeps_existing_kb_hashes() -> None:
    """The shipped demo KB is scriptless; its kb_hash is unchanged."""
    from ecgpipeline.content_hash import _NO_SCRIPTS_HASH, compute_kb_hash
    from symptom_detection.ecg_scripts import NO_SCRIPTS_HASH

    assert _NO_SCRIPTS_HASH == NO_SCRIPTS_HASH
    stamp = json.loads((REPO_ROOT / "data" / "demo" / "kb" / "kb_stamp.json").read_text(encoding="utf-8"))
    # the tracked stamp is master's (scripts_hash ''); identity comes from the graph, never from the stamp value
    from app.kb_identity import scripts_hash_for_graph

    assert scripts_hash_for_graph(REPO_ROOT / "data" / "demo" / "kb" / "Graph.graphml") == NO_SCRIPTS_HASH
    for scripts in (stamp["scripts_hash"], NO_SCRIPTS_HASH):
        assert compute_kb_hash(stamp["graph_sha256"], scripts, stamp["kb_uid"], "") == stamp["kb_hash"]


def test_job_with_scriptless_kb_does_not_409_on_the_scripts_hash(tmp_path: Path) -> None:
    from fastapi import HTTPException

    from app.evaluation_job import _scripts_hash
    from symptom_detection.ecg_scripts import NO_SCRIPTS_HASH

    folder = tmp_path / "kb"
    folder.mkdir()
    shutil.copyfile(GRAPH_SRC, folder / "Graph.graphml")
    try:
        value = _scripts_hash(folder / "Graph.graphml")
    except HTTPException as exc:  # pragma: no cover - the failure this test guards
        pytest.fail(f"scriptless KB answered {exc.status_code}: {exc.detail}")
    assert value == NO_SCRIPTS_HASH


def test_stamp_with_empty_scripts_hash_keys_the_rules_step_like_every_other_path(tmp_path: Path) -> None:
    """A stamp saying scripts_hash '' must not make evaluation key the rules step differently from NO_SCRIPTS_HASH."""
    from app.cache_keys import build_rule_inputs, rule_key_hash
    from app.evaluation_job import _scripts_hash
    from app.kb_identity import scripts_hash_for_graph
    from symptom_detection.ecg_scripts import NO_SCRIPTS_HASH

    plain = tmp_path / "plain"
    plain.mkdir()
    shutil.copyfile(GRAPH_SRC, plain / "Graph.graphml")
    stamped = tmp_path / "stamped"
    stamped.mkdir()
    shutil.copyfile(GRAPH_SRC, stamped / "Graph.graphml")
    (stamped / "kb_stamp.json").write_text(
        json.dumps({"schema": 1, "kb_hash": "kb1:0000000000000000", "graph_sha256": "x", "scripts_hash": "",
                    "kb_uid": "u", "finished_at": "2026-01-01T00:00:00+00:00"}),
        encoding="utf-8",
    )

    def key(graph: Path, scripts: str) -> str:
        return rule_key_hash(build_rule_inputs(values_key="v", kb_hash="kb", scripts_hash=scripts,
                                               delineation_key="d", strategy="s"))

    assert _scripts_hash(stamped / "Graph.graphml") == NO_SCRIPTS_HASH
    assert key(stamped, _scripts_hash(stamped / "Graph.graphml")) == key(plain, scripts_hash_for_graph(plain / "Graph.graphml"))
    assert key(stamped, _scripts_hash(stamped / "Graph.graphml")) == key(plain, NO_SCRIPTS_HASH)


def test_start_job_accepts_the_scriptless_kb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real ``start_job`` gate on a real scriptless KB: it must get past the scripts-hash identity check."""
    from fastapi import HTTPException

    import app.evaluation_job as jobmod
    import ecgpipeline.paths as paths
    from app.evaluation_job import put_setup, start_job
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    record = datasets / "demo" / "records" / RECORD
    record.mkdir(parents=True)
    for name in ("signal.npy", "label.json", "context.txt"):
        shutil.copyfile(DEMO / "records" / RECORD / name, record / name)
    shutil.copyfile(DEMO / "dataset.json", datasets / "demo" / "dataset.json")
    (datasets / "demo" / "records.csv").write_text(f"record_id\n{RECORD}\n", encoding="utf-8")
    graph_root = tmp_path / "graphs"
    (graph_root / "kb").mkdir(parents=True)
    shutil.copyfile(GRAPH_SRC, graph_root / "kb" / "Graph.graphml")
    monkeypatch.setattr(paths, "GENERATED_ROOT", tmp_path / "generated")
    monkeypatch.setattr(paths, "DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", tmp_path / "splits")
    saved = save_split("demo", [RECORD], [])
    manifest = put_setup(
        {
            "patient_values": {"version": "V2", "model": "fake-map"},
            "reasoning": {"version": "V9", "model": "fake-reason"},
            "judge": {"version": "v1", "model": "fake-judge"},
        },
        kb="kb/Graph.graphml",
        graph_root=graph_root,
        delineator="NeurokitDwt",
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="demo",
        cohort_record_ids=[SIGNAL_ID],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    jobmod._ACTIVE_JOB = None
    try:
        payload = start_job(
            [],
            setup_id=manifest["setup_id"],
            delineator=None,
            cost_limit_usd=1.0,
            splits={},
            kb="kb/Graph.graphml",
            graph_root=graph_root,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
    except HTTPException as exc:
        pytest.fail(f"scriptless KB refused with {exc.status_code}: {exc.detail}")
    finally:
        jobmod._ACTIVE_JOB = None
    assert isinstance(payload, dict)
