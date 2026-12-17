"""STA-332: one evaluation job folder, one cost writer, grouped stage phases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
RECORD = "dataset:synthetic/rec1"


def _agents() -> dict:
    return {
        "patient_values": {"version": "V2", "model": "fake-map"},
        "reasoning": {"version": "V9", "model": "fake-reason"},
        "judge": {"version": "v1", "model": "fake-judge"},
    }


def _confirm(root: Path):
    from app.experiment_run import confirm_experiment
    from reasoning.preclose import resolve_preclose_config

    return confirm_experiment(
        root,
        actual_kb_hash="kb-real",
        kb_locator="graphs/demo.graphml",
        dataset_namespace="synthetic",
        import_fingerprint="import-1",
        split_id="split-1",
        split_fingerprint="split-fp",
        cohort_record_ids=[RECORD],
        delineator={"strategy": "NeurokitProminence", "version": "prominence", "package_version": "0"},
        agents=_agents(),
        mode="rules_only",
        preclose=resolve_preclose_config(
            {"enabled": False, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}
        ),
        git_commit="abc",
    )


def _complete(usd: float = 0.0, **extra: object) -> dict:
    payload = {
        "status": "complete",
        "usage": {"usd": usd, "calls": 0 if usd == 0 else 1, "usd_known": True},
    }
    payload.update(extra)
    return payload


def test_stage_keys_ignore_the_job_log_and_a_raised_stage_stays_open(tmp_path: Path, monkeypatch) -> None:
    from evaluation.setup import ENGINE_REVISIONS

    revisions = dict(ENGINE_REVISIONS)
    plain = tmp_path / "plain"
    logged = tmp_path / "logged"
    manifest = _confirm(plain)
    logged_manifest = _confirm(logged)
    kwargs = dict(
        dataset_namespace="synthetic",
        record_id=RECORD,
        actual_kb_hash="kb-real",
        waveform_digest="wave-1",
        fs=500,
        lead_order=["I", "II"],
        produce_delineation=lambda **_k: _complete(),
        produce_mapping=lambda **_k: _complete(
            0.0,
            rules_projection={"values": {"age": 70}, "unknown": []},
            rules_projection_digest="proj-1",
            context_digest="ctx-1",
            documents=[],
            digest="map-1",
        ),
        produce_rules=lambda **_k: _complete(),
        requested_stages=["delineation", "mapping", "rules"],
    )
    from app.experiment_run import run_record

    first = run_record(plain, manifest, **kwargs, labels_digest="lb1:test")
    job_dir = logged / "runs" / "job-1"
    second = run_record(logged, logged_manifest, job_run_dir=job_dir, **kwargs, labels_digest="lb1:test")
    third = run_record(logged, logged_manifest, job_run_dir=job_dir, **kwargs, labels_digest="lb1:test")
    assert second["stage_keys"] == first["stage_keys"]
    assert third["stage_keys"]["rules"] == first["stage_keys"]["rules"]
    assert third["result"]["stages"]["rules"]["cache_hit"] is True
    assert ENGINE_REVISIONS == revisions
    assert (job_dir / "run_log.jsonl").is_file()
    assert not (job_dir / "cost.jsonl").exists()
    events = [
        json.loads(line)
        for line in (job_dir / "run_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rules_hits = [
        event
        for event in events
        if event.get("event") == "stage" and event.get("stage") == "rules" and event.get("state") == "end" and event.get("cache_hit")
    ]
    assert rules_hits
    assert rules_hits[-1]["usd"] == 0
    attempt_logs = list((logged / "by-digest").rglob("run_log.jsonl"))
    assert attempt_logs == []

    from run_records.log import append_event
    from run_records.manifest import finalize_manifest, start_manifest
    from run_records.reader import read_run

    broken = tmp_path / "broken"
    broken_manifest = _confirm(broken)
    run = broken / "runs" / "job-open"
    start_manifest(run, kind="evaluation_job", run_id="job-open", metadata={"kb_hash": "kb-real"})

    def boom(**_kwargs):
        raise RuntimeError("producer stopped")

    outcome = run_record(
        broken,
        broken_manifest,
        dataset_namespace="synthetic",
        record_id=RECORD,
        actual_kb_hash="kb-real",
        waveform_digest="wave-1",
        fs=500,
        lead_order=["I"],
        produce_delineation=lambda **_k: _complete(),
        produce_mapping=boom,
        produce_rules=lambda **_k: _complete(),
        requested_stages=["delineation", "mapping", "rules"],
        job_run_dir=run,
        labels_digest="lb1:test",
    )
    assert outcome["status"] != "complete"
    finalize_manifest(run, status="incomplete")
    tree = read_run(run)
    mapping = next(phase for phase in tree.phases if phase.phase_id == "mapping")
    assert mapping.status == "interrupted"
    assert tree.status != "completed"
    # A still-running manifest keeps an open stage as running. The kernel does not guess.
    live = tmp_path / "live"
    start_manifest(live, kind="evaluation_job", run_id="live")
    append_event(live, {"event": "stage", "stage": "rules", "state": "start", "record_id": RECORD})
    assert read_run(live).phases[0].status == "running"
    del monkeypatch


def test_job_entry_writes_one_folder_and_one_money_number(tmp_path: Path, monkeypatch) -> None:
    """One es2 job. Scripted models sit at the real factories, not at ``run_patient_mapping``."""
    import numpy as np

    from app.evaluation_job import put_setup, start_job
    from reasoning.harness import (
        ScriptedChatModel,
        ai_stop,
        ai_tool_call,
        zero_beat_039c_fixture,
        zero_beat_submit_script,
    )

    quote = "Age is 70 years."
    datasets = tmp_path / "datasets"
    record = datasets / "synth" / "records" / "rec1"
    record.mkdir(parents=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nrec1\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    np.save(record / "signal.npy", np.zeros((12, 40), dtype=np.float32))
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    (record / "label.json").write_text(
        json.dumps(
            {
                "fs": 500,
                "n_samples": 40,
                "channels": leads,
                "dataset": "synth",
                "record_id": "rec1",
                "diagnoses": [{"id": "dx", "label": "N"}],
            }
        ),
        encoding="utf-8",
    )
    (record / "context.txt").write_text(quote + "\n", encoding="utf-8")
    signal_id = "dataset:synth/rec1"

    import ecgpipeline.paths as paths
    import mapping.paths as mapping_paths
    import networkx as nx
    from app.mapping_service import set_artifact_root
    from evaluation.datasets import DatasetSignalSource, DatasetStore
    from evaluation.splits import save_split
    from symptom_detection.delineation_cache import CACHE
    import symptom_detection.signal_eval as signal_eval

    monkeypatch.setattr(paths, "GENERATED_ROOT", tmp_path / "generated")
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delin-cache")
    CACHE.clear()
    monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", tmp_path / "splits")
    monkeypatch.setattr(paths, "DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.ui_preferences.PREFERENCES_PATH", tmp_path / "prefs.json")
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "map-runs")
    set_artifact_root(tmp_path / "artifacts")
    store = DatasetStore(datasets)
    monkeypatch.setattr(
        signal_eval,
        "_SOURCE_FOR",
        lambda _sid, **_kwargs: DatasetSignalSource(store),
    )
    monkeypatch.setattr("app.signal_sources.source_for", lambda sid, **kwargs: DatasetSignalSource(store))

    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    built = zero_beat_039c_fixture().graph
    built.nodes["age"]["datatype"] = "number"
    built.nodes["age"]["Name"] = "Age"
    nx.write_graphml(built, graph_dir / "demo.graphml")
    features = graph_dir / "ecg_features"
    features.mkdir()
    (features / "age.py").write_text("VALUE = 1\n", encoding="utf-8")

    class _Cache:
        covered_ranges = [(0, 40)]
        stamped_strategy = "GroundTruthLudb"

        def uncovered(self, _start, _end):
            return []

    monkeypatch.setattr("symptom_detection.signal_eval.fill_delineation", lambda **_k: None)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (object(), name))
    monkeypatch.setattr("symptom_detection.delineation_cache.get_cache", lambda *_a, **_k: _Cache())
    monkeypatch.setattr(
        "symptom_detection.delineation_selection.artifact_from_cache",
        lambda _cache: {
            "beats": [],
            "delineation_status": "ok",
            # These fixture ECG nodes only store type and unit, so they have no
            # ecg_feature. A flat zero-beat window still reaches evaluate_rules
            # unless the selection covers no-QRS. nx.write_graphml raises on a
            # dict attribute; it does not drop one.
            "no_qrs_ranges": [[0, 10**9]],
        },
    )
    monkeypatch.setattr(
        "app.signal_service.evaluate_signal_against_graph",
        lambda **_k: {"status": "complete", "heartbeat_count": 0, "patient_values_mode": "exact"},
    )
    monkeypatch.setattr("app.evaluation_job.score_from_label_file", lambda *_a, **_k: _complete())

    def _price(message, usd: float):
        message.response_metadata = {
            "token_usage": {"prompt_tokens": 8, "completion_tokens": 2, "cost": usd},
        }
        message.usage_metadata = {
            "input_tokens": 8,
            "output_tokens": 2,
            "total_tokens": 10,
            "cost": usd,
        }
        return message

    def _worker():
        steps = [
            ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
            ai_tool_call(
                "submit_value",
                {"node": "age", "value": 70, "polarity": "asserted", "quotes": [quote]},
                call_id="s",
            ),
            ai_tool_call(
                "submit_context_note",
                {"text": "Age is relevant.", "quotes": [quote], "why_relevant": "opens Long QT"},
                call_id="n",
            ),
            ai_stop("done"),
        ]
        return ScriptedChatModel(
            responses=[_price(step, round(0.21 + index * 0.01, 2)) for index, step in enumerate(steps)]
        )

    class _Lead(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            import re

            blob = "\n".join(str(getattr(item, "content", "") or "") for item in messages)
            found = re.findall(r"note_[0-9a-f]+", blob)
            note = found[-1] if found else "note_missing"
            if not self.responses:
                self.responses = [
                    _price(
                        ai_tool_call(
                            "review_note",
                            {"note_id": note, "verdict": "supported", "reason": "the quote states the age"},
                            call_id="rv",
                        ),
                        0.31,
                    ),
                    _price(ai_tool_call("finish", {}, call_id="fin"), 0.32),
                    _price(ai_stop("done"), 0.33),
                ]
            return super()._generate(messages, stop, run_manager, **kwargs)

    class _Reason(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if self.cursor >= len(self.responses):
                raise RuntimeError("reasoning script exhausted")
            return super()._generate(messages, stop, run_manager, **kwargs)

    class _Judge(ScriptedChatModel):
        seen: int = 0
        model_name: str = "fake-judge"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            from langchain_core.messages import AIMessage

            user = ""
            for item in messages:
                user = str(getattr(item, "content", "") or "")
            if user.startswith("Request: trace"):
                body = {
                    "efficiency": None,
                    "efficiency_reason": None,
                    "factuality": None,
                    "factuality_reason": None,
                    "completeness": "complete",
                    "completeness_reason": "Checked.",
                }
            else:
                body = {
                    "efficiency": "efficient",
                    "efficiency_reason": "One step.",
                    "factuality": "factual",
                    "factuality_reason": "Matches.",
                    "completeness": None,
                    "completeness_reason": None,
                }
            self.seen += 1
            self.responses = [_price(AIMessage(content=json.dumps(body)), round(0.5 + self.seen * 0.01, 2))]
            self.cursor = 0
            return super()._generate(messages, stop, run_manager, **kwargs)

    made = {"map": 0}

    def chat_openai(*args, **_kwargs):
        use_case = args[0] if args else ""
        if use_case == "reasoning_judge":
            return _Judge(responses=[])
        made["map"] += 1
        if made["map"] == 1:
            return _worker()
        return _Lead(responses=[])

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)
    monkeypatch.setattr(
        "app.reasoning_service.LLM_FACTORY",
        lambda: _Reason(
            responses=[
                _price(step, round(0.41 + index * 0.01, 2))
                for index, step in enumerate(zero_beat_submit_script())
            ]
        ),
    )
    import inspect

    from app import reasoning_service
    from reasoning.context_tabs import IdleContextTabsModel
    from reasoning.qualifier_eval import IdleQualifierEvalModel
    from reasoning.signal_check import IdleSignalCheckModel

    real_load = reasoning_service.load_package_run

    def _load(agent_name: str):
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

    monkeypatch.setattr(reasoning_service, "load_package_run", _load)

    saved = save_split("synth", ["rec1"], [])
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph_dir,
        delineator="GroundTruthLudb",
        reasoning=True,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[signal_id],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    import app.evaluation_job as jobmod

    jobmod._ACTIVE_JOB = None
    published = start_job(
        [{"signal_id": signal_id, "step": "judge"}],
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=20.0,
        splits={},
        kb="demo.graphml",
        graph_root=graph_dir,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=manifest,
    )
    row = published["tests"][0]
    assert row["status"] == "complete", row.get("failure")
    runs = tmp_path / "generated" / "evaluation_setups" / "runs"
    job_dir = next(path for path in runs.iterdir() if (path / "run_manifest.json").is_file())
    assert not (tmp_path / "generated" / "evaluation_setups" / "jobs").exists()
    manifest_payload = json.loads((job_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest_payload["kind"] == "evaluation_job"
    attempt = Path(row["folder"])

    def _lines(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _usd(item: dict) -> float:
        value = item.get("usd")
        if value is None:
            value = item.get("cost_usd")
        return float(value)

    ledger = _lines(job_dir / "cost.jsonl")
    assert not list(attempt.rglob("cost.jsonl")), "a run keeps no per-run cost file"
    children = [
        item["ledger_row"]
        for path in attempt.rglob("record.jsonl")
        for item in _lines(path)
        if item.get("kind") == "model_call"
    ]
    assert ledger
    assert len(ledger) == len(children)
    pool = [round(_usd(item), 2) for item in children]
    for item in ledger:
        usd = round(_usd(item), 2)
        assert usd in pool, item
        pool.remove(usd)
        assert item["phase"] in {"mapping", "reasoning", "judge"}
        assert item["signal_id"] == signal_id
        assert item.get("usd_known") is not False
    assert pool == []
    assert {item["phase"] for item in ledger} == {"mapping", "reasoning", "judge"}
    lead_prices = {0.31, 0.32, 0.33}
    assert lead_prices <= {round(_usd(item), 2) for item in ledger}
    lead_files = [path for path in attempt.rglob("record.jsonl") if path.parent.name == "mapping_lead"]
    assert lead_files
    lead_rows = [
        item["ledger_row"] for path in lead_files for item in _lines(path) if item.get("kind") == "model_call"
    ]
    assert lead_prices <= {round(_usd(item), 2) for item in lead_rows}
    events = _lines(job_dir / "run_log.jsonl")
    ends = [event for event in events if event.get("event") == "stage" and event.get("state") == "end"]
    assert ends
    assert all(event.get("usd") is not None for event in ends)
    end_usd = round(sum(float(event["usd"]) for event in ends), 2)
    ledger_usd = round(sum(_usd(item) for item in ledger), 2)
    usage = json.loads((attempt / "usage.json").read_text(encoding="utf-8"))
    assert usage["usd"] == pytest.approx(ledger_usd)
    assert end_usd == pytest.approx(ledger_usd)
    listed = client.get("/api/runs?source=evaluation").json()["runs"]
    assert [item["run_id"] for item in listed] == [f"evaluation:runs/{job_dir.name}"]
    assert listed[0]["kind"] == "evaluation_job"


def test_bind_paid_fallback_writes_zero_rows_when_the_callback_wrote(tmp_path: Path) -> None:
    from langchain_core.messages import AIMessage

    from app.evaluation_cost import cost_context, job_budget, load_rows
    from graph_building.cost import RunCostCallback, load_step_cost_series
    from reasoning.harness import ScriptedChatModel
    from run_records import bound_agent

    message = AIMessage(content="ok")
    message.usage_metadata = {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}
    message.response_metadata = {"token_usage": {"prompt_tokens": 2, "completion_tokens": 1, "cost": 0.2}}
    job = tmp_path / "job"
    child = tmp_path / "child"
    from app.evaluation_cost import bind_paid_llm

    with job_budget(1.0, run_path=job):
        with cost_context(job, phase="judge", signal_id=RECORD):
            model = bind_paid_llm(ScriptedChatModel(responses=[message]))
            callback = RunCostCallback(child, "fake-judge")
            model.callbacks = [callback]
            with bound_agent(child, agent_id="judge", role="judge"):
                model.invoke("score")
    ledger = load_rows(job)
    child_rows = load_step_cost_series(child)
    assert len(ledger) == 1
    assert len(child_rows) == 1
    assert ledger[0]["phase"] == "judge"
    assert ledger[0]["signal_id"] == RECORD
    assert child_rows[0]["agent_id"] == "judge"


def test_unknown_ledger_stays_null_and_legacy_kind_is_not_listed(tmp_path: Path, monkeypatch) -> None:
    from run_records.manifest import start_manifest

    root = tmp_path / "evaluation_setups"
    monkeypatch.setattr("app.inspector_service.evaluation_runs_root", lambda: root)
    for name in (
        "reasoning_runs_root",
        "build_runs_root",
        "mapping_runs_root",
        "mapping_lead_runs_root",
        "case_runs_root",
    ):
        monkeypatch.setattr("app.inspector_service." + name, lambda path=tmp_path / "empty": path)
    unknown = root / "runs" / "job-unknown"
    start_manifest(unknown, kind="evaluation_job", run_id="job-unknown")
    (unknown / "cost.jsonl").write_text(
        '{"model": "x", "prompt_tokens": 1, "completion_tokens": 1, "usd_known": false}\n',
        encoding="utf-8",
    )
    from run_records.manifest import finalize_manifest

    finalize_manifest(unknown, status="completed")
    legacy = root / "old-eval"
    start_manifest(legacy, kind="evaluation", run_id="old-eval")
    listed = client.get("/api/runs?source=evaluation")
    assert listed.status_code == 200
    ids = [row["run_id"] for row in listed.json()["runs"]]
    assert ids == ["evaluation:runs/job-unknown"]
    tree = client.get("/api/runs/evaluation:runs/job-unknown/tree").json()
    assert tree["cost_usd"] is None


def test_run_id_for_path_rejects_escapes_and_resolves_real_folders(tmp_path: Path, monkeypatch) -> None:
    from app.inspector_service import run_id_for_path, run_id_under_roots
    from run_records.manifest import start_manifest

    roots = {
        "evaluation": "C:/Data/evaluation_setups",
        "case": "C:/Data/case_sessions",
        "build": "//server/share/runs",
    }
    assert run_id_under_roots(r"C:\Data\evaluation_setups\runs\job", roots) == "evaluation:runs/job"
    assert run_id_under_roots("c:/data/evaluation_setups/runs/job", roots) == "evaluation:runs/job"
    assert run_id_under_roots("//server/share/runs/build_1", roots) == "build:build_1"
    assert run_id_under_roots(r"C:\Data\evaluation_setups\..\outside", roots) is None
    assert run_id_under_roots("D:/Data/evaluation_setups/runs/job", roots) is None
    assert run_id_under_roots("/var/other/runs/job", {"evaluation": "/var/evaluation"}) is None

    folder = tmp_path / "runs" / "job-real"
    start_manifest(folder, kind="evaluation_job", run_id="job-real")
    monkeypatch.setattr("app.inspector_service.evaluation_runs_root", lambda: tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    for name in (
        "reasoning_runs_root",
        "build_runs_root",
        "mapping_runs_root",
        "mapping_lead_runs_root",
        "case_runs_root",
    ):
        monkeypatch.setattr("app.inspector_service." + name, lambda path=empty: path)
    found = run_id_for_path(folder)
    assert found == "evaluation:runs/job-real"
    assert client.get(f"/api/runs/{found}/tree").status_code == 200
    assert run_id_for_path(tmp_path / "missing-child") is None
    outside = tmp_path.parent / "outside-sta332"
    assert run_id_for_path(outside) is None
    assert run_id_for_path(folder / ".." / ".." ) is None


def test_omitted_provider_cost_stops_the_budget(tmp_path: Path) -> None:
    """A model that returns no charge writes one unknown row and the next call stops."""
    from langchain_core.messages import AIMessage

    from app.evaluation_cost import current_budget, job_budget, load_rows
    from graph_building.cost import CostLimitReached, RunCostCallback
    from ecgpipeline.step_records import cost_rows as step_cost_rows
    from reasoning.harness import ScriptedChatModel

    calls = {"n": 0}

    class Silent(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            calls["n"] += 1
            result = super()._generate(messages, stop, run_manager, **kwargs)
            message = result.generations[0].message
            meta = dict(getattr(message, "response_metadata", None) or {})
            token_usage = dict(meta.get("token_usage") or {})
            token_usage.pop("cost", None)
            meta["token_usage"] = token_usage
            message.response_metadata = meta
            llm_output = getattr(result, "llm_output", None) or {}
            output_usage = llm_output.get("token_usage") if isinstance(llm_output, dict) else None
            if isinstance(output_usage, dict):
                output_usage.pop("cost", None)
            return result

    model = Silent(responses=[AIMessage(content="a"), AIMessage(content="b")])
    child = tmp_path / "child"
    job = tmp_path / "job"
    callback = RunCostCallback(child, "silent")
    with job_budget(1.0, run_path=job):
        model.invoke("hi", config={"callbacks": [callback]})
        child_rows = step_cost_rows(child)
        ledger = load_rows(job)
        assert len(child_rows) == 1
        assert child_rows[0]["usd_known"] is False
        assert len(ledger) == 1
        assert ledger[0]["usd_known"] is False
        assert ledger[0]["usd_source"] == "unknown"
        assert ledger[0].get("usd") is None
        assert current_budget().blocks() is True
        with pytest.raises(CostLimitReached):
            model.invoke("again", config={"callbacks": [callback]})
    assert calls["n"] == 1


def test_production_cost_path_does_not_import_the_test_harness() -> None:
    import ast

    root = Path(__file__).resolve().parents[2]
    files = list((root / "src" / "graph_building").glob("*.py"))
    files.append(root / "src" / "app" / "evaluation_cost.py")
    offenders: list[str] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "reasoning.harness" in node.module:
                offenders.append(f"{path}:{node.lineno}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "reasoning.harness" in alias.name:
                        offenders.append(f"{path}:{node.lineno}")
    assert offenders == []


def _hold_migration_lock(lock_path: str, ready, release) -> None:
    from ecgpipeline.store_writer import blocking_file_lock

    with blocking_file_lock(Path(lock_path)):
        ready.set()
        release.wait(5)


def test_ledger_total_is_null_when_empty_and_zero_when_known(tmp_path: Path) -> None:
    from app.evaluation_cost import emit_usage
    from app.evaluation_job import _ledger_cost_usd
    from app.mapping_service import run_patient_mapping

    empty = tmp_path / "empty"
    empty.mkdir()
    assert _ledger_cost_usd(empty) is None
    zero = tmp_path / "zero"
    emit_usage(usd=0.0, model="free", usd_known=True, run_path=zero)
    assert _ledger_cost_usd(zero) == 0.0
    unknown = tmp_path / "unknown"
    emit_usage(usd=None, model="x", usd_known=False, run_path=unknown)
    assert _ledger_cost_usd(unknown) is None
    free = run_patient_mapping(
        [{"name": "note", "text": "Age is 70 years."}],
        [{"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age"}],
        model="frozen-map",
        execution_profile="free",
    )
    assert free["usage"]["usd"] == 0.0
    assert free["usage"]["usd_known"] is True
    refused = run_patient_mapping(
        [{"name": "note", "text": "Age is 70 years."}],
        [{"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age"}],
        model="frozen-map",
    )
    assert refused["reason"] == "mapping needs a numeric cost limit"
    assert refused["new_spend"]["usd"] == 0.0
    assert refused["new_spend"]["usd_known"] is True


def test_scores_span_always_ends_and_mapping_start_has_a_prefix(tmp_path: Path) -> None:
    from app.experiment_run import run_record
    from run_records.manifest import start_manifest

    root = tmp_path / "exp"
    manifest = _confirm(root)
    job = tmp_path / "job"
    start_manifest(job, kind="evaluation_job", run_id="job")
    run_record(
        root,
        manifest,
        dataset_namespace="synthetic",
        record_id=RECORD,
        actual_kb_hash="kb-real",
        waveform_digest="wave-1",
        fs=500,
        lead_order=["I"],
        produce_delineation=lambda **_k: _complete(),
        produce_mapping=lambda **_k: _complete(request_key="abcdef1234567890"),
        produce_rules=lambda **_k: _complete(),
        produce_score=None,
        requested_stages=["delineation", "mapping", "rules", "scores"],
        job_run_dir=job,
        labels_digest="lb1:test",
    )
    events = [
        json.loads(line)
        for line in (job / "run_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mapping = [event for event in events if event.get("stage") == "mapping"]
    assert mapping[0]["state"] == "start"
    assert mapping[0]["key_prefix"]
    assert mapping[-1]["state"] == "end"
    assert mapping[-1]["key_prefix"] == "abcdef123456"
    scores = [event for event in events if event.get("stage") == "scores"]
    assert [event["state"] for event in scores] == ["start", "end"]
