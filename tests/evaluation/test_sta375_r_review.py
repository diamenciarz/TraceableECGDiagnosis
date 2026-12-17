"""R1–R8 checks from the e180ae77 re-review. Real consumers, fake transport only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from tests.evaluation.test_sta375_foundation import (
    QUOTE,
    TAIL,
    _agents,
    _confirm,
    _isolate,
    _write_record,
)

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _spike(n: int = 40) -> np.ndarray:
    matrix = np.zeros((12, n), dtype=np.float32)
    matrix[:, n // 2] = 1.0
    return matrix


class _FiducialAlgo:
    def __init__(self) -> None:
        self.calls = 0
        self.peak = 8

    def delineate(self, signal):
        self.calls += 1
        if self.peak < 0:
            raise RuntimeError("delineator failed on a non-flat span")
        beat = HeartbeatRecord(
            beat_id=1,
            boundary=BeatBoundary(start=0, end=20),
            leads={"II": {"R_peaks": int(self.peak)}},
        )
        return signal, [beat]


def test_r1_selected_beats_survive_without_the_mutable_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    record = datasets / "synth" / "records" / "rec1"
    record.mkdir(parents=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nrec1\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    np.save(record / "signal.npy", _spike())
    (record / "label.json").write_text(json.dumps({
        "fs": 500, "n_samples": 40, "channels": LEADS, "dataset": "synth", "record_id": "rec1",
        "diagnoses": [{"id": "dx", "label": "N"}],
    }), encoding="utf-8")
    (record / "context.txt").write_text(QUOTE, encoding="utf-8")
    signal_id = "dataset:synth/rec1"
    manifest = _confirm(tmp_path, signal_id, datasets)
    algo = _FiducialAlgo()
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (algo, name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: ScriptedChatModel(responses=[
        ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
        ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
        ai_stop("done"),
    ]))
    from app.evaluation_job import start_job
    from evaluation.setup import artifact_digest
    from symptom_detection.delineation_cache import CACHE

    graph = tmp_path / "graphs"

    def _run(force: bool = False):
        return start_job(
            [
                {"signal_id": signal_id, "step": "delineation", "force": force},
                {"signal_id": signal_id, "step": "rules"},
            ],
            setup_id=manifest["setup_id"],
            delineator=None,
            cost_limit_usd=1.0,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )

    first = _run()
    assert first["tests"][0]["status"] == "complete", first["tests"][0].get("failure")
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir

    attempt = record_dir(
        GENERATED_ROOT / "evaluation_setups", manifest["setup_digest"],
        dataset_namespace="synth", record_id=signal_id,
    )
    selected = read_json(attempt / "index.json")
    stored = read_json(attempt / "attempts" / selected["selected_attempt"] / "result.json")
    beats = stored["result"]["stages"]["delineation"]["output"]["beats"]
    first_digest = stored["result"]["stages"]["delineation"]["digest"]
    assert beats[0]["leads"]["II"]["R_peaks"] == 8
    assert artifact_digest(stored["result"]["stages"]["delineation"]["output"]) == first_digest
    calls_after_first = algo.calls

    algo.peak = 18
    second = _run(force=True)
    assert second["tests"][0]["status"] == "complete", second["tests"][0].get("failure")
    selected = read_json(attempt / "index.json")
    stored = read_json(attempt / "attempts" / selected["selected_attempt"] / "result.json")
    forced = stored["result"]["stages"]["delineation"]["output"]["beats"]
    assert forced[0]["leads"]["II"]["R_peaks"] == 18
    assert stored["result"]["stages"]["delineation"]["digest"] != first_digest
    assert algo.calls > calls_after_first

    CACHE.clear()
    from app.signal_service import evaluate_signal_against_graph

    calls_before_reload = algo.calls
    evaluated = evaluate_signal_against_graph(
        graph_relative_path="demo.graphml",
        signal_id=signal_id,
        graph_root=graph,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        delineation_strategy="GroundTruthLudb",
        reasoning_agent=False,
        accept_session=False,
        patient_values={"age": 70},
        patient_values_mode="exact",
        selected_delineation={**stored["result"]["stages"]["delineation"]["output"], "digest": stored["result"]["stages"]["delineation"]["digest"]},
        app_reasoning_cache=False,
    )
    peaks = [
        int(beat["r_peak_sample"])
        for beat in evaluated.get("beats") or []
        if isinstance(beat, dict) and beat.get("r_peak_sample") is not None
    ]
    assert algo.calls == calls_before_reload
    assert peaks == [18]
    assert evaluated["heartbeat_count"] == 1

    algo.peak = -1
    (record / "label.json").write_text(json.dumps({
        "fs": 250, "n_samples": 40, "channels": LEADS, "dataset": "synth", "record_id": "rec1",
        "diagnoses": [{"id": "dx", "label": "N"}],
    }), encoding="utf-8")
    failed = start_job(
        [{"signal_id": signal_id, "step": "delineation", "force": True}],
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=1.0,
        splits={},
        kb="demo.graphml",
        graph_root=graph,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=manifest,
    )
    assert failed["tests"][0]["status"] == "incomplete"
    assert "non-flat" in str(failed["tests"][0].get("failure") or "")


def test_r2_confirm_uses_the_saved_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text=QUOTE)
    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    saved = save_split("synth", ["rec1"], ["other"])
    graph = tmp_path / "graphs"
    graph.mkdir()
    from tests.evaluation.test_sta375_foundation import _graph
    _graph(graph)
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator="GroundTruthLudb",
        cohort_record_ids=[signal_id],
        dataset_namespace="synth",
        split_id=saved["version"],
        split_fingerprint=None,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    assert manifest["split_id"] == saved["version"]
    assert len(manifest["split_fingerprint"]) == 64
    assert manifest["transport"]["patient_assignment"]["model"]
    with pytest.raises(HTTPException, match="Invalid split version.") as invalid_split:
        put_setup(
            _agents(),
            kb="demo.graphml",
            graph_root=graph,
            delineator="GroundTruthLudb",
            cohort_record_ids=[signal_id],
            dataset_namespace="synth",
            split_id="sp1-not-a-real-split",
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
        )
    assert invalid_split.value.status_code == 400


def test_r3_public_parser_expands_rules_and_cli_shows_the_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import list_public_evaluations, parse_cells, start_job

    with pytest.raises(HTTPException, match="unknown step"):
        parse_cells([{"signal_id": "dataset:synth/rec1", "step": "scores"}])
    with pytest.raises(HTTPException, match="unknown step"):
        parse_cells([{"signal_id": "dataset:synth/rec1", "step": "mapping"}])
    cells = parse_cells([
        {"signal_id": "dataset:synth/rec1", "step": "rules", "force": True},
        {"signal_id": "dataset:synth/rec1", "step": "delineation", "force": True},
    ])
    assert [item["step"] for item in cells] == ["rules", "delineation"]
    assert all(item.get("force") for item in cells)

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text=QUOTE)
    manifest = _confirm(tmp_path, signal_id, datasets)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_FiducialAlgo(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: ScriptedChatModel(responses=[
        ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
        ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
        ai_stop("done"),
    ]))
    outcome = start_job(
        cells,
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=1.0,
        splits={},
        kb="demo.graphml",
        graph_root=tmp_path / "graphs",
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=manifest,
    )
    row = outcome["tests"][0]
    assert row["status"] == "complete", row.get("failure")
    assert row["free"]["verdict"] in {"pass", "fail"}
    assert "mapping" not in row["cells"]
    assert "scores" not in row["cells"]
    listed = list_public_evaluations()
    assert any(item.get("signal_id") == signal_id for item in listed["evaluations"])
    from app.evaluation_job import show_public_evaluation

    shown = show_public_evaluation(outcome["folder"])
    assert shown["schema_version"] == "es2"
    assert shown["tests"][0]["status"] == "complete"
    assert shown["totals"]["tests"] >= 1


def test_r5_jobs_do_not_share_a_sink_and_the_session_refuses_without_a_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.mapping_service as mapping_service
    from app.evaluation_cost import emit_usage, job_budget
    from app.mapping_service import run_patient_mapping
    from mapping.cache import MappingExtractionCache

    monkeypatch.setattr(mapping_service, "_ARTIFACT_ROOT", tmp_path / "artifacts")
    extract = MappingExtractionCache(tmp_path / "extract")

    node = {"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age", "description": "", "unit": "years"}

    class _Metered(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            message = result.generations[0].message
            message.usage_metadata = {"input_tokens": 3, "output_tokens": 2, "cost": 0.25}
            emit_usage(usd=0.25, model="frozen-map", prompt_tokens=3, completion_tokens=2)
            return result

    def factory(_spec):
        return _Metered(responses=[
            ai_tool_call("read_document", {"doc": "note", "page": 1}, call_id="r"),
            ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
            ai_stop("done"),
        ])

    with job_budget(0.25, run_path=tmp_path / "job-a"):
        first = run_patient_mapping(
            [{"name": "note", "text": QUOTE}], [node], model="frozen-map", signal_id="dataset:synth/a",
            llm_factory=factory, run_root=tmp_path / "a", provider="local", base_url="http://frozen.example",
            cache=extract,
        )
    with job_budget(0.25, run_path=tmp_path / "job-b"):
        second = run_patient_mapping(
            [{"name": "note", "text": QUOTE + " tail"}], [node], model="frozen-map", signal_id="dataset:synth/b",
            llm_factory=factory, run_root=tmp_path / "b", provider="local", base_url="http://frozen.example",
            cache=extract,
        )
    from app.evaluation_cost import load_rows

    assert first.get("new_spend", {}).get("usd_known") is True
    assert first["new_spend"]["calls"] == 3
    assert second["status"] == "complete"
    assert len(load_rows(tmp_path / "job-a")) == 3
    assert len(load_rows(tmp_path / "job-b")) == 3
    assert second["new_spend"]["usd"] == 0.75

    seen: list[tuple] = []
    live_prefs = {"base_url": "http://live.example"}

    def chat(*_args, **kwargs):
        seen.append((kwargs.get("provider"), kwargs.get("base_url"), kwargs.get("model")))
        live_prefs["base_url"] = "http://mutated.example"
        return factory({})

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)
    with job_budget(1.0, run_path=tmp_path / "job-c"):
        routed = run_patient_mapping(
            [{"name": "note", "text": "Age is 72 years."}], [node], model="frozen-map",
            signal_id="dataset:synth/c", run_root=tmp_path / "c",
            provider="local", base_url="http://frozen.example",
            cache=extract,
        )
    assert routed["status"] == "complete"
    assert seen
    assert all(item == ("local", "http://frozen.example", "frozen-map") for item in seen)
    assert live_prefs["base_url"] == "http://mutated.example"

    from app.case_session import CaseSession

    class Stub:
        patient_values = {"note": "keep"}
        patient_context_missing = None
        assign_fn = None

        def __init__(self) -> None:
            import threading
            self.events = []
            self._mapping_done = threading.Event()
            self._first_chunk = threading.Event()
            self._stop = threading.Event()

        def _mapping_payload(self):
            return {"assignments": [], "mapping_artifact": {
                "status": "incomplete",
                "reason": "mapping needs a numeric cost limit",
            }}

        def _emit(self, *_args, **_kwargs):
            self.events.append(_args)

        def _start_context(self):
            return None

    session = Stub()
    CaseSession._run_mapping(session)
    assert session.events[0][1] == "needs_budget"
    assert session.patient_values == {"note": "keep"}


def test_r8_bound_tool_reads_the_seeded_mapping_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import networkx as nx
    from app.evaluation_cost import job_budget
    from app.mapping_service import run_patient_mapping, set_artifact_root
    from reasoning.read_tools import make_read_tools_from_case
    from reasoning.seed import seed_reasoning_run

    import mapping.paths as mapping_paths
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    set_artifact_root(tmp_path / "artifacts")
    text = f"{QUOTE}\n{'z' * 13000}\n{TAIL}"
    node = {"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age", "description": "", "unit": "years"}
    worker = ScriptedChatModel(responses=[
        *(ai_tool_call("read_document", {"doc": "note", "page": n}, call_id=f"r{n}") for n in (1, 2, 3)),
        ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
        ai_stop("done"),
    ])
    with job_budget(1.0, run_path=tmp_path / "budget"):
        artifact = run_patient_mapping(
            [{"name": "note", "link": "notes/note.txt", "text": text}],
            [node], model="frozen-map", signal_id="dataset:synth/rec1",
            llm_factory=lambda _spec: worker, run_root=tmp_path / "work",
        )
    graph = nx.DiGraph()
    graph.add_node("age", type="Patient", datatype="number", Name="Age")
    state = seed_reasoning_run(
        tmp_path / "run",
        graph=graph,
        visualization=[],
        beats=[],
        patient_values={"age": 70},
        patient_values_mode="exact",
        mapping_bundle=artifact,
        config={"preclose": {"enabled": False, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}},
    )
    case = state.read().payload("case")
    tools = make_read_tools_from_case(case)
    names = [tool.name for tool in tools]
    assert "read_mapping_evidence" in names
    found = next(tool for tool in tools if tool.name == "read_mapping_evidence")
    payload = json.loads(found.invoke({}))
    assert any(TAIL in str(row.get("text") or "") for row in payload["documents"])
    assert payload["assignments"]
    assert payload["assignments"][0]["quotes"] == [QUOTE]


def test_r4_judge_uses_the_real_service_and_a_stopped_judge_is_incomplete(tmp_path: Path) -> None:
    from app.evaluation_job import judge_selected_reasoning
    from app.reasoning_judge import JudgeReply
    from graph_building.cost import CostLimitReached

    manifest = {
        "kb_locator": "",
        "agents": {
            "judge": {"version": "v1", "model": "frozen-judge"},
            "reasoning": {"version": "V8", "model": "frozen-reason"},
        },
        "transport": {
            "reasoning_judge": {"provider": "local", "base_url": "http://frozen.example", "model": "frozen-judge"},
            "diagnosis_reasoning": {"provider": "local", "base_url": "http://frozen.example", "model": "frozen-reason"},
        },
    }

    def client(messages):
        user = next(item["content"] for item in messages if item.get("role") == "user")
        if user.startswith("Request: trace"):
            body = {
                "efficiency": None, "efficiency_reason": None,
                "factuality": None, "factuality_reason": None,
                "completeness": "complete", "completeness_reason": "Checked.",
            }
        else:
            body = {
                "efficiency": "efficient", "efficiency_reason": "One step.",
                "factuality": "factual", "factuality_reason": "Matches.",
                "completeness": None, "completeness_reason": None,
            }
        return JudgeReply(text=json.dumps(body), cost_usd=0.1, prompt_tokens=2, completion_tokens=2)

    trace = [
        {"kind": "tool", "content": {"name": "read_document", "args": {"name": "referral"}}},
        {"kind": "tool_result", "content": {"output": "age 70"}},
    ]

    def _reason(text: str) -> dict:
        return {
            "status": "complete",
            "report": text,
            "text": text,
            "trace": trace,
            "log": {"report": [{"type": "text", "markdown": text}]},
        }

    from app.evaluation_cost import job_budget

    with job_budget(10, run_path=tmp_path / "judge-budget"):
        first = judge_selected_reasoning(
            signal_id="dataset:synth/rec1",
            reasoning_output=_reason("age 70"),
            manifest=manifest,
            work=tmp_path / "j1",
            client=client,
        )
        second = judge_selected_reasoning(
            signal_id="dataset:synth/rec1",
            reasoning_output=_reason("age 71"),
            manifest=manifest,
            work=tmp_path / "j2",
            client=client,
        )
    assert first["status"] == "complete"
    assert first["model"] == "frozen-judge"
    assert first["usage"]["usd"] == 0.1 or first["judge"]["cost"]["usd"]
    assert first["judge"] != second["judge"]

    def stopped(_messages):
        raise CostLimitReached()

    with job_budget(1, run_path=tmp_path / "judge-stopped"):
        blocked = judge_selected_reasoning(
            signal_id="dataset:synth/rec1",
            reasoning_output=_reason("age 70"),
            manifest=manifest,
            work=tmp_path / "j3",
            client=stopped,
        )
    assert blocked["status"] == "stopped_cost_cap"
    assert blocked.get("stopped_reason") == "cost_limit"


def test_r6_corrupt_mapping_projection_is_not_a_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mapping.paths as mapping_paths
    from app.evaluation_cost import job_budget
    from app.mapping_service import run_patient_mapping, set_artifact_root

    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    root = tmp_path / "artifacts"
    set_artifact_root(root)
    node = {"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age", "description": "", "unit": "years"}
    calls = {"n": 0}

    def factory(_spec):
        calls["n"] += 1
        return ScriptedChatModel(responses=[
            ai_tool_call("read_document", {"doc": "note", "page": 1}, call_id="r"),
            ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
            ai_stop("done"),
        ])

    with job_budget(1.0, run_path=tmp_path / "budget"):
        run_patient_mapping(
            [{"name": "note", "text": QUOTE}], [node], model="frozen-map",
            signal_id="dataset:synth/rec1", llm_factory=factory, run_root=tmp_path / "work",
        )
    stored = next(root.rglob("*.json"))
    payload = json.loads(stored.read_text(encoding="utf-8"))
    payload["rules_projection"]["values"]["age"] = 99
    stored.write_text(json.dumps(payload), encoding="utf-8")
    calls["n"] = 0
    with job_budget(1.0, run_path=tmp_path / "budget-2"):
        again = run_patient_mapping(
            [{"name": "note", "text": QUOTE}], [node], model="frozen-map",
            signal_id="dataset:synth/rec1", llm_factory=factory, run_root=tmp_path / "work-2",
        )
    assert again["rules_projection"]["values"]["age"] == 70
    assert again.get("cache_hit") is not True


def test_r7_metadata_labels_are_unknown_and_modes_score_separately(tmp_path: Path) -> None:
    import networkx as nx
    from app.evaluation_job import score_from_label_file

    metadata = tmp_path / "meta"
    metadata.mkdir()
    (metadata / "label.json").write_text(json.dumps({"fs": 500, "channels": LEADS, "n_samples": 8}), encoding="utf-8")
    unknown = score_from_label_file(metadata / "label.json", {"diagnosis_ranking": []})
    assert unknown["status"] == "unknown"
    assert unknown["free"]["verdict"] is None

    labeled = tmp_path / "labeled"
    labeled.mkdir()
    (labeled / "label.json").write_text(json.dumps({
        "fs": 500, "channels": LEADS, "n_samples": 8,
        "diagnoses": [{"id": "1", "label": "Parent"}, {"id": "2", "label": "Blocked", "group": "must_not_call"}],
    }), encoding="utf-8")
    graph = nx.DiGraph()
    graph.add_node("Child", type="Diagnosis")
    graph.add_node("Parent", type="Diagnosis")
    graph.add_edge("Child", "Parent", relationship="subtype_of")
    nx.write_graphml(graph, tmp_path / "kb.graphml")
    rules = {
        "diagnosis_ranking": [{"name": "Child", "active": True, "citations": ["rule"]}],
        "rules": {"visualization": [{"rule_name": "ChildRule", "satisfied": True, "resulting_diagnoses": ["Child"]}]},
    }
    reasoning = {"ledger": {"rows": {"Blocked": {"status": "present"}}}}
    scored = score_from_label_file(
        labeled / "label.json", rules, reasoning_output=reasoning,
        graph_path="kb.graphml", graph_root=tmp_path,
    )
    assert scored["status"] == "complete"
    assert scored["free"]["verdict"] == "pass"
    assert scored["reasoning"]["verdict"] == "fail"


def test_preclose_qualifier_and_click_keep_the_captured_off_switch(tmp_path: Path) -> None:
    import networkx as nx
    from app.reasoning_service import _install_click_case
    from reasoning.qualifier_eval import run_qualifier_eval_phase
    from reasoning.run_config import load_effective_config
    from reasoning.run_state import ReasoningRunState
    from reasoning.seed import seed_reasoning_run

    graph = nx.DiGraph()
    graph.add_node("DxA", type="Diagnosis")
    run = tmp_path / "run"
    seed_reasoning_run(
        run, graph=graph, visualization=[], beats=[],
        config={"preclose": {"enabled": False, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}},
    )
    captured = load_effective_config(run, "V8")
    assert captured["preclose"]["enabled"] is False
    state = ReasoningRunState.load(run)
    run_qualifier_eval_phase(state, llm=object(), graph=graph, visualization=[], config=captured)
    _install_click_case(
        run, agent_name="V8", graph_path="", graph_run_key="", signal_id="",
        slot_range="all", case={"candidates": [{"id": "DxA"}], "visualization": []},
        graph=graph, graph_root=None, signal_root=None, uploaded_root=None,
        delineation_strategy=None, previous_run_id="",
    )
    assert load_effective_config(run, "V8")["preclose"]["enabled"] is False
