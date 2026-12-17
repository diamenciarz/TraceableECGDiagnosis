"""Case B item 8: every reasoning step writes ``work/steps/<id>/`` (messages + record).

Runs the real evaluation job (mapping worker + lead, reasoning lead, workers, judge)
with scripted models standing in for the provider only.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _agents() -> dict:
    return {
        "patient_values": {"version": "V2", "model": "fake-map"},
        "reasoning": {"version": "V9", "model": "fake-reason"},
        "judge": {"version": "v1", "model": "fake-judge"},
    }


def _complete(usd: float = 0.0, **extra: object) -> dict:
    payload = {
        "status": "complete",
        "usage": {"usd": usd, "calls": 0 if usd == 0 else 1, "usd_known": True},
    }
    payload.update(extra)
    return payload


CODE_ONLY_STEPS = {
    "context_tabs",
    "delineation",
    "rules",
    "report",
    "fallback_report",
    "finalize_scores",
    "signal_flags",
}

LEAD_REASONING = "The window has no analysable beats, so I report that before anything else."


def _run_job(tmp_path: Path, monkeypatch, extra_cells: list[dict] | None = None) -> tuple[Path, Path]:
    """One es2 job; returns ``(job_dir, attempt)``."""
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
                _price(
                    step.model_copy(update={"additional_kwargs": {"reasoning_content": LEAD_REASONING}})
                    if index == 0
                    else step,
                    round(0.41 + index * 0.01, 2),
                )
                for index, step in enumerate(zero_beat_submit_script())
            ]
        ),
    )
    import inspect

    from app import reasoning_service
    from reasoning.context_tabs import IdleContextTabsModel
    from reasoning.qualifier_eval import IdleQualifierEvalModel
    from app.evaluation_cost import bind_paid_llm
    from reasoning.signal_check import IdleSignalCheckModel

    real_load = reasoning_service.load_package_run

    def _load(agent_name: str):
        fn = real_load(agent_name)
        accepted = inspect.signature(fn).parameters

        def run(*args, **kwargs):
            if "signal_check_llm" in accepted and kwargs.get("signal_check_llm") is None:
                # Booked like a real model: by the paid gate at call end (STA-469).
                kwargs["signal_check_llm"] = bind_paid_llm(IdleSignalCheckModel())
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
        [{"signal_id": signal_id, "step": "judge"}, {"signal_id": signal_id, "step": "scores"}]
        + [{"signal_id": signal_id, **cell} for cell in (extra_cells or [])],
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
    return job_dir, attempt


def _lines(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture()
def job(tmp_path: Path, monkeypatch):
    return _run_job(tmp_path, monkeypatch)


def _steps(attempt: Path) -> dict[str, Path]:
    from ecgpipeline.worker_threads import worker_id_from_dir_name

    root = attempt / "work" / "steps"
    assert root.is_dir(), "no work/steps/ in the attempt"
    return {worker_id_from_dir_name(p.name): p for p in sorted(root.iterdir()) if p.is_dir()}


def test_every_step_has_started_and_finished(job) -> None:
    _job_dir, attempt = job
    steps = _steps(attempt)
    code_and_model = {
        "lead",
        "mapping_lead",
        "signal_check",
        "context_tabs",
        "delineation",
        "rules",
        "report",
        "fallback_report",
        "finalize_scores",
    }
    assert code_and_model <= set(steps), sorted(steps)
    assert any(name.startswith("mapping:") for name in steps), sorted(steps)
    for name, folder in steps.items():
        kinds = [row["kind"] for row in _lines(folder / "record.jsonl")]
        assert kinds[0] == "started" and kinds[-1] == "finished", (name, kinds)
        assert kinds.count("started") == 1 and kinds.count("finished") == 1, (name, kinds)
        middle = kinds[1:-1]
        if name in CODE_ONLY_STEPS:
            assert kinds == ["started", "finished"], (name, kinds)
        elif name.startswith("mapping:"):
            assert set(middle) == {"model_call", "pages"} and middle[-1] == "pages", (name, kinds)
        elif name == "lead":
            assert {"model_call", "system", "task", "thought", "tool_call", "tool_result"} == set(middle), (name, kinds)
            assert middle.index("system") < middle.index("task") < middle.index("model_call"), kinds
        elif name in {"signal_check"}:
            assert set(middle) == {"model_call", "worker_event"}, (name, kinds)
            assert [row["event"] for row in _lines(folder / "record.jsonl") if "event" in row][0] == "started"
        else:
            assert middle and set(middle) == {"model_call"}, (name, kinds)
    # code-only steps carry their own facts
    delineation = _lines(steps["delineation"] / "record.jsonl")[-1]
    # STA-500: delineation and rules are audit rows, not timers; timings.jsonl carries the clock.
    assert "n_beats" in delineation and "ts_start" not in delineation and "ts_end" not in delineation
    rules = _lines(steps["rules"] / "record.jsonl")[-1]
    assert "rule_ids" in rules and "ts_start" not in rules


def test_lead_transcript_keeps_reasoning_and_the_tool_call(job) -> None:
    _job_dir, attempt = job
    steps = _steps(attempt)
    lines = _lines(steps["lead"] / "messages.jsonl")
    assert lines, "lead has no transcript"
    with_reasoning = [row for row in lines if row.get("reasoning") == LEAD_REASONING]
    assert with_reasoning, "the lead's reasoning text was dropped"
    first = with_reasoning[0]
    assert first["kwargs"]["tool_calls"], "the reasoning turn lost its tool call"
    types = {row["kwargs"].get("type") for row in lines}
    assert {"human", "ai", "tool"} <= types
    for name in ("mapping_lead", "signal_check"):
        assert (steps[name] / "messages.jsonl").is_file(), name
    mapping = next(path for name, path in steps.items() if name.startswith("mapping:"))
    mapping_lines = _lines(mapping / "messages.jsonl")
    assert any(row["kwargs"].get("tool_calls") for row in mapping_lines), "mapping worker tool calls missing"


def test_model_calls_are_the_ledger_one_to_one(job) -> None:
    job_dir, attempt = job
    steps = _steps(attempt)
    calls = [
        row
        for folder in steps.values()
        for row in _lines(folder / "record.jsonl")
        if row["kind"] == "model_call"
    ]
    ledger = [row for row in _lines(job_dir / "cost.jsonl") if row.get("kind") != "retry"]
    assert ledger and calls
    ledger_ids = [row["call_id"] for row in ledger]
    assert all(ledger_ids), "a ledger row has no call_id"
    assert len(set(ledger_ids)) == len(ledger_ids)
    call_ids = [row["call_id"] for row in calls]
    assert sorted(call_ids) == sorted(ledger_ids)
    ledger_usd = sum(float(row.get("cost_usd") if row.get("cost_usd") is not None else row.get("usd") or 0) for row in ledger)
    steps_usd = sum(float(row["cost_usd"] or 0) for row in calls)
    assert steps_usd == pytest.approx(ledger_usd)
    for row in calls:
        for field in (
            "ts_start", "ts_end", "step_id", "model", "prompt_tokens", "completion_tokens",
            "reasoning_tokens", "cached_tokens", "cache_write_tokens", "cost_usd", "cache_hit",
            "call_id", "retries", "error",
        ):
            assert field in row, (field, row)


def test_step_paths_are_windows_safe(job) -> None:
    _job_dir, attempt = job
    assert (attempt / "work" / "steps").is_dir()
    for path in (attempt / "work" / "steps").rglob("*"):
        assert ":" not in path.relative_to(attempt).as_posix(), path


# --- workers, retries, embeddings, adapter ---------------------------------


def _run_workers(tmp_path: Path):
    from tests.reasoning.test_sta166_lead_worker import _run_three_kinds

    work = tmp_path / "attempt" / "work"
    state = _run_three_kinds(work / "reasoning")
    return work, state


def test_tree_qualifier_and_signal_check_write_step_records(tmp_path: Path) -> None:
    from ecgpipeline.step_records import load_messages, load_records
    from reasoning.run_state import discard_reasoning_run_state

    work, state = _run_workers(tmp_path)
    try:
        for step_id, tool in (
            ("tree:Long_QT", "return_result"),
            ("qualifier:q_habitus", "return_condition"),
            ("signal_check", None),
        ):
            records = load_records(work / "reasoning", step_id)
            kinds = [row["kind"] for row in records]
            assert "started" in kinds and "finished" in kinds, (step_id, kinds)
            assert "model_call" in kinds, (step_id, kinds)
            messages = load_messages(work / "reasoning", step_id)
            assert messages, step_id
            if tool:
                called = [
                    call["name"] for row in messages for call in row["kwargs"].get("tool_calls") or []
                ]
                assert tool in called, (step_id, called)
        for path in (work / "steps").iterdir():
            assert ":" not in path.name
        # the old per-worker transcript location is gone: one writer, one place
        assert not list((work / "reasoning" / "workers").rglob("messages.jsonl"))
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_ask_worker_question_and_answer_are_recorded(tmp_path: Path) -> None:
    from ecgpipeline.step_records import load_records
    from reasoning.worker_log import record_worker_event

    run_dir = tmp_path / "attempt" / "work" / "reasoning"
    record_worker_event(run_dir, "qualifier_eval:q1", "started", {"qualifier": "q1"})
    record_worker_event(run_dir, "qualifier_eval:q1", "question", {"text": "which page?"})
    record_worker_event(run_dir, "qualifier_eval:q1", "answer", {"text": "page 2"})
    record_worker_event(run_dir, "qualifier_eval:q1", "result", {"applies": True})
    kinds = [row["kind"] for row in load_records(run_dir, "qualifier:q1")]
    assert kinds == ["started", "tool_call", "tool_result", "finished"]


def test_retry_and_embedding_rows_are_ledger_linked(tmp_path: Path) -> None:
    from app.evaluation_cost import cost_context, emit_retry_row, job_budget, load_rows
    from ecgpipeline.step_records import load_records
    from graph_building.cost import append_cost_row, record_embedding_cost
    from run_records.context import bound_agent

    job_dir = tmp_path / "job"
    run_dir = tmp_path / "job" / "attempts" / "a" / "work" / "reasoning"
    run_dir.mkdir(parents=True)

    class Embedder:
        model = "openai/text-embedding-3-small"
        last_usage = {"prompt_tokens": 7, "cost": 0.0004}

    with job_budget(None, run_path=job_dir, prices={}, unlimited=True):
        with cost_context(job_dir, phase="reasoning"):
            with bound_agent(run_dir, agent_id="qualifier_eval:q1", role="qualifier_eval"):
                emit_retry_row({"call_id": "call-1", "attempt": 1, "reason": "429", "status_code": 429})
                append_cost_row(
                    run_dir,
                    {
                        "model": "m",
                        "category": "completion",
                        "prompt_tokens": 3,
                        "completion_tokens": 2,
                        "cost_usd": 0.1,
                        "usd_source": "provider",
                        "call_id": "call-1",
                        "agent_id": "qualifier_eval:q1",
                        "role": "qualifier_eval",
                    },
                )
                record_embedding_cost(Embedder())
    records = load_records(run_dir, "qualifier:q1")
    kinds = [row["kind"] for row in records]
    assert kinds.count("retry") == 1
    calls = [row for row in records if row["kind"] == "model_call"]
    assert len(calls) == 2
    chat = next(row for row in calls if row["call_id"] == "call-1")
    assert chat["retries"] == 1 and chat["cost_usd"] == pytest.approx(0.1)
    embedding = next(row for row in calls if row.get("embedding"))
    assert embedding["cost_usd"] == pytest.approx(0.0004) and embedding["call_id"]
    ledger_ids = {row["call_id"] for row in load_rows(job_dir) if row.get("kind") != "retry"}
    assert {row["call_id"] for row in calls} <= ledger_ids


def test_openrouter_reasoning_text_reaches_the_stored_message() -> None:
    from ecgpipeline.llm_resilience import ResilientChatOpenAI
    from ecgpipeline.step_records import serialize_message

    llm = ResilientChatOpenAI(model="m", api_key="x", base_url="http://localhost:1")
    response = {
        "id": "r1",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning": "Check the J point first.",
                    "reasoning_details": [{"type": "reasoning.text", "text": "Check the J point first."}],
                },
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "completion_tokens_details": {"reasoning_tokens": 2}},
    }
    message = llm._create_chat_result(response).generations[0].message
    assert message.additional_kwargs["reasoning_content"] == "Check the J point first."
    assert message.additional_kwargs["reasoning_details"]
    assert serialize_message(message)["reasoning"] == "Check the J point first."
    bare = dict(response, choices=[{**response["choices"][0], "message": {"role": "assistant", "content": "hi"}}])
    plain = llm._create_chat_result(bare).generations[0].message
    assert "reasoning_content" not in plain.additional_kwargs
    assert "reasoning" not in serialize_message(plain)


def test_reader_projects_steps_and_timing_from_the_records(job) -> None:
    from run_records.reader import read_step_records, step_timing_table

    job_dir, attempt = job
    work = attempt / "work"
    steps = read_step_records(work)
    assert {"lead", "rules", "delineation"} <= set(steps)
    assert steps["lead"]["has_messages"] and not steps["rules"]["has_messages"]
    ledger = _lines(job_dir / "cost.jsonl")
    table = {row["step_id"]: row for row in step_timing_table(work, ledger)}
    assert table["lead"]["n_model_calls"] >= 1 and table["lead"]["cost_usd"] > 0
    assert table["lead"]["ts_start"] and table["lead"]["ts_end"]
    assert not table["rules"]["ts_end"]  # STA-500: no fake timer on the case build
    total = sum(row["cost_usd"] or 0 for row in table.values())
    ledger_total = sum(float(r.get("cost_usd") or 0) for r in ledger if r.get("kind") != "retry")
    assert total == pytest.approx(ledger_total)


# --- mapping worker: failed and cache-hit steps ----------------------------


def _mapping_records(run_root: Path) -> list[dict]:
    folders = list((run_root).rglob("steps/mapping%3A*"))
    assert len(folders) == 1, folders
    return _lines(folders[0] / "record.jsonl")


def test_mapping_step_ok_after_a_nudge_records_the_nudge(tmp_path: Path) -> None:
    from mapping.types import STATUS_READ
    from reasoning.harness import ScriptedChatModel, ai_stop
    from tests.mapping.test_caseB_mapping_contract import FULL, _read, _run, _submit

    model = ScriptedChatModel(
        responses=[ai_stop("done"), _read(), _submit("age", 61, "age: 61", "sub-age"), ai_stop("ok")]
    )
    result = _run(model, FULL, tmp_path)
    assert result.status == STATUS_READ
    records = _mapping_records(tmp_path / "runs")
    assert [row["kind"] for row in records] == ["started", "pages", "finished"]
    assert records[1]["nudges"] == 1 and records[1]["pages_served"] == [1]
    assert records[2]["status"] == "ok" and records[2]["cache_hit"] is False


def test_mapping_step_unread_document_is_failed_with_an_error(tmp_path: Path) -> None:
    from mapping.types import STATUS_FAILED
    from reasoning.harness import ScriptedChatModel, ai_stop
    from tests.mapping.test_caseB_mapping_contract import FULL, _leaves, _run

    model = ScriptedChatModel(responses=[ai_stop("done")])
    result = _run(model, FULL, tmp_path, nodes=_leaves(with_sex=False))
    assert result.status == STATUS_FAILED
    records = _mapping_records(tmp_path / "runs")
    assert [row["kind"] for row in records] == ["started", "pages", "error", "finished"]
    assert records[1]["status"] == STATUS_FAILED and records[1]["pages_served"] == []
    assert records[2]["error"].startswith("document_not_read")
    finished = records[3]
    assert finished["status"] == "failed" and finished["error"] == result.error
    assert finished["cache_hit"] is False


def test_mapping_step_cache_hit_is_a_step_without_a_model_call(tmp_path: Path) -> None:
    from mapping.types import STATUS_READ
    from reasoning.harness import ScriptedChatModel, ai_stop
    from tests.mapping.test_caseB_mapping_contract import FULL, _doc, _leaves, _read, _submit
    from mapping.cache import MappingExtractionCache
    from mapping.worker import run_document_worker

    def run(model, runs: str):
        return run_document_worker(
            _doc(FULL),
            _leaves(with_sex=False),
            model,
            page_chars=4000,
            model="scripted",
            patient_id="p1",
            cache=MappingExtractionCache(tmp_path / "cache"),
            run_root=tmp_path / runs,
        )

    first_model = ScriptedChatModel(responses=[_read(), _submit("age", 61, "age: 61", "sub-age"), ai_stop("ok")])
    first = run(first_model, "runs1")
    assert first.status == STATUS_READ and not first.cache_hit
    assert [row["kind"] for row in _mapping_records(tmp_path / "runs1")] == ["started", "pages", "finished"]

    idle = ScriptedChatModel(responses=[])
    second = run(idle, "runs2")
    assert second.cache_hit and idle.captured_messages == []
    records = _mapping_records(tmp_path / "runs2")
    assert [row["kind"] for row in records] == ["started", "finished"]
    assert records[0]["cache_hit"] is True
    assert records[1]["status"] == "ok" and records[1]["cache_hit"] is True
    assert records[1]["n_model_calls"] == 0 and records[1]["n_candidates"] == len(first.candidates)


# --- delineation step carries the stamp ------------------------------------

from tests.reasoning.test_caseB_delineation_stamp import _seed as _seed_demo  # noqa: E402
from tests.reasoning.test_caseB_delineation_stamp import world  # noqa: E402,F401


def _delineation_finished(run_dir: Path) -> dict:
    rows = _lines(run_dir / "steps" / "delineation" / "record.jsonl")
    assert [row["kind"] for row in rows] == ["started", "finished"]
    return rows[-1]


def test_delineation_step_carries_the_stamp_digest_and_hit_or_miss(world) -> None:  # noqa: F811
    from reasoning.run_scope import load_run_scope

    _state, first_dir = _seed_demo(world, "run1")
    stamp = load_run_scope(first_dir)["delineation_stamp"]
    assert len(stamp["delineator_identity_digest"]) == 64
    first = _delineation_finished(first_dir)
    assert first["digest"] == stamp["delineator_identity_digest"]
    assert first["delineation_key"] == stamp["delineation_key"]
    assert first["strategy"] == stamp["delineation_strategy"]
    assert first["cache_hit"] is False and first["n_beats"] == 11

    _state, second_dir = _seed_demo(world, "run2")
    second_stamp = load_run_scope(second_dir)["delineation_stamp"]
    second = _delineation_finished(second_dir)
    assert second["digest"] == second_stamp["delineator_identity_digest"] == first["digest"]
    assert second["cache_hit"] is True


# --- one writer, one location: the old parallel logs are gone ---------------


def test_no_parallel_logs_are_written_in_the_attempt(job) -> None:
    """Item 8: no worker ``events.jsonl``, no lead ``execution_log.jsonl``, no per-run ``cost.jsonl``."""
    job_dir, attempt = job
    retired = {"events.jsonl", "execution_log.jsonl", "cost.jsonl"}
    found = sorted(path.relative_to(attempt).as_posix() for path in attempt.rglob("*") if path.name in retired)
    assert found == []
    assert (job_dir / "cost.jsonl").is_file(), "the job ledger stays the one money file"


def test_lead_turn_rows_and_worker_events_live_in_the_step_records(job) -> None:
    from ecgpipeline.step_records import execution_rows, worker_events

    _job_dir, attempt = job
    work = attempt / "work"
    reasoning = work / "reasoning"
    rows = execution_rows(reasoning)
    assert {"system", "task", "thought", "tool_call", "tool_result"} <= {row["kind"] for row in rows}
    assert [row["kind"] for row in rows][:2] == ["system", "task"]
    events = worker_events(reasoning, "signal_check")
    assert [event["kind"] for event in events][0] == "started"
    assert "result" in {event["kind"] for event in events}


def test_run_reader_reads_the_attempt_from_the_step_records(job) -> None:
    from ecgpipeline.step_records import cost_rows
    from run_records.reader import read_run
    from run_records.money import sum_row_cost_usd

    _job_dir, attempt = job
    reasoning = attempt / "work" / "reasoning"
    rows = cost_rows(reasoning)
    assert rows, "the reasoning run paid for model calls"
    run = read_run(reasoning)
    phase = run.phases[0]
    assert run.cost_usd == pytest.approx(sum_row_cost_usd(rows))
    assert {agent.agent_id for agent in phase.agents} == {"V9", "signal_check:signal_check"}
    assert sum(agent.call_count for agent in phase.agents) > 0
    timing = {row["step_id"]: row for row in phase.step_timing}
    assert {"lead", "rules", "delineation"} <= set(timing)
    assert timing["lead"]["n_model_calls"] >= 1 and timing["lead"]["ts_end"]
    # a mapping folder is a run of its own: its money is the model calls of its steps
    mapping_folder = next((attempt / "work" / "mapping" / "patient").iterdir())
    mapping_run = read_run(mapping_folder)
    assert mapping_run.cost_usd == pytest.approx(sum_row_cost_usd(cost_rows(mapping_folder)))
