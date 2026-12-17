"""F1–F6 checks from the 651faa16 shipping review. One record, fake transport."""

from __future__ import annotations

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
from graph_building.cost import CostLimitReached

from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from tests.evaluation.test_sta375_foundation import QUOTE, _agents, _graph, _isolate

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SIGNAL = "dataset:synth/rec1"


@pytest.fixture(autouse=True)
def _clear_delineation_cache():
    from symptom_detection.delineation_cache import CACHE

    CACHE.clear()
    yield
    CACHE.clear()


def _spike(n: int = 40, height: float = 1.0) -> np.ndarray:
    matrix = np.zeros((12, n), dtype=np.float32)
    matrix[:, n // 2] = height
    return matrix


def _label(fs: int, channels: list[str], diagnoses: list[dict] | None) -> str:
    body: dict = {
        "fs": fs,
        "n_samples": 40,
        "channels": channels,
        "dataset": "synth",
        "record_id": "rec1",
    }
    if diagnoses is not None:
        body["diagnoses"] = diagnoses
    return json.dumps(body)


class _NamedAlgo:
    def __init__(self) -> None:
        self.calls = 0

    def delineate(self, signal):
        self.calls += 1
        channels = signal.get("channels") if isinstance(signal, dict) else getattr(signal, "channels", {})
        name = next(iter(channels or {"II": ()}))
        beat = HeartbeatRecord(
            beat_id=1,
            boundary=BeatBoundary(start=0, end=20),
            leads={str(name): {"R_peaks": 8}},
        )
        return signal, [beat]


def _record(datasets: Path, *, channels: list[str] | None = None, diagnoses: list[dict] | None = None, height: float = 1.0) -> Path:
    record = datasets / "synth" / "records" / "rec1"
    record.mkdir(parents=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nrec1\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    np.save(record / "signal.npy", _spike(height=height))
    (record / "label.json").write_text(_label(500, channels or LEADS, diagnoses), encoding="utf-8")
    (record / "context.txt").write_text(QUOTE, encoding="utf-8")
    return record


def _confirm(tmp_path: Path, datasets: Path, *, held_out: bool = False):
    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", [] if held_out else ["rec1"], ["rec1"] if held_out else [])
    return put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator="GroundTruthLudb",
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[SIGNAL],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )


def _run(tmp_path: Path, manifest: dict, cells: list[dict], *, limit: float | None = 1.0):
    from app.evaluation_job import start_job

    return start_job(
        cells,
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=limit,
        splits={},
        kb="demo.graphml",
        graph_root=tmp_path / "graphs",
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=manifest,
    )


def _mapper(doc: str = "context"):
    return ScriptedChatModel(responses=[
        ai_tool_call("read_document", {"doc": doc, "page": 1}, call_id="r"),
        ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
        ai_stop("done"),
    ])


def _status(tmp_path: Path, manifest: dict) -> dict:
    from app.evaluation_job import list_cells, plan_request

    listed = list_cells(kb="demo.graphml", graph_root=tmp_path / "graphs")
    plan = plan_request(
        [{"signal_id": SIGNAL, "step": "delineation"}, {"signal_id": SIGNAL, "step": "rules"}],
        kb="demo.graphml",
        setup_id=manifest["setup_id"],
        graph_root=tmp_path / "graphs",
    )
    return {"listed": listed, "plan": plan, "row": (listed.get("status") or {}).get(SIGNAL) or {}}


def test_f1_lead_order_changes_the_delineation_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    record = _record(datasets, diagnoses=[{"id": "dx", "label": "N"}])
    manifest = _confirm(tmp_path, datasets)
    algo = _NamedAlgo()
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (algo, name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    first = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert first["tests"][0]["status"] == "complete", first["tests"][0].get("failure")
    calls = algo.calls
    reordered = ["II", *LEADS[2:], "I"]
    (record / "label.json").write_text(_label(500, reordered, [{"id": "dx", "label": "N"}]), encoding="utf-8")
    state = _status(tmp_path, manifest)
    assert state["row"]["delineation"] == "outdated"
    assert state["plan"]["cells"][0]["action"] == "compute"
    second = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert second["tests"][0]["status"] == "complete", second["tests"][0].get("failure")
    assert algo.calls > calls
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir

    attempt = record_dir(GENERATED_ROOT / "evaluation_setups", manifest["setup_digest"], dataset_namespace="synth", record_id=SIGNAL)
    selected = read_json(attempt / "index.json")
    stored = read_json(attempt / "attempts" / selected["selected_attempt"] / "result.json")
    beats = stored["result"]["stages"]["delineation"]["output"]["beats"]
    assert "II" in beats[0]["leads"]
    assert "I" not in beats[0]["leads"]


def test_f2_status_follows_waveform_leads_and_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    record = _record(datasets, diagnoses=[{"id": "dx", "label": "N"}])
    manifest = _confirm(tmp_path, datasets)
    algo = _NamedAlgo()
    chats: list[str] = []

    def chat(*_a, **_k):
        chats.append("call")
        return _mapper()

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (algo, name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)
    first = _run(tmp_path, manifest, [
        {"signal_id": SIGNAL, "step": "delineation", "force": True},
        {"signal_id": SIGNAL, "step": "rules", "force": True},
    ])
    assert first["tests"][0]["status"] == "complete", first["tests"][0].get("failure")
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir

    attempt = record_dir(GENERATED_ROOT / "evaluation_setups", manifest["setup_digest"], dataset_namespace="synth", record_id=SIGNAL)
    selected = read_json(attempt / "index.json")
    stored = read_json(attempt / "attempts" / selected["selected_attempt"] / "result.json")
    stages = stored["result"]["stages"]
    assert stages["delineation"].get("cache_hit") is not True
    assert stages["rules"].get("cache_hit") is not True
    assert algo.calls >= 1

    np.save(record / "signal.npy", _spike(height=0.5))
    waveform = _status(tmp_path, manifest)
    assert waveform["row"]["delineation"] == "outdated"
    assert waveform["plan"]["cells"][0]["action"] == "compute"
    calls = algo.calls
    rerun = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert rerun["tests"][0]["status"] == "complete", rerun["tests"][0].get("failure")
    assert algo.calls > calls
    np.save(record / "signal.npy", _spike(height=0.5))

    (record / "label.json").write_text(_label(500, LEADS, [{"id": "dx", "label": "Other"}]), encoding="utf-8")
    labels = _status(tmp_path, manifest)
    assert labels["row"]["delineation"] == "done"
    # STA-392: a diagnosis edit is re-scored on the stored outputs, not marked outdated.
    assert labels["row"]["rules"] == "done"
    assert labels["row"]["scores"] == "done"
    assert labels["listed"]["notes"][SIGNAL]["scores"] == "re-scored against current labels"
    calls = algo.calls
    chats_before = len(chats)
    rescored = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert rescored["tests"][0]["status"] == "complete", rescored["tests"][0].get("failure")
    assert algo.calls == calls
    assert len(chats) == chats_before

    (record / "signal.npy").unlink()
    missing = _status(tmp_path, manifest)
    assert missing["row"]["delineation"] == "unavailable"
    assert str(missing["row"].get("input") or "").startswith("unavailable:")


def test_f3_http_and_cli_share_the_public_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _record(datasets, diagnoses=None)
    manifest = _confirm(tmp_path, datasets, held_out=True)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_NamedAlgo(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    outcome = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    folder = Path(outcome["folder"])
    assert folder.name != "evaluation_setups"
    assert (folder / "evaluation.json").is_file()
    row = outcome["tests"][0]
    assert row["set"] == "held-out"
    assert row["free"]["verdict"] is None
    assert outcome["totals"]["unknown"] == 1
    assert outcome["totals"]["free_fail"] == 0
    assert outcome["kb"] == manifest["kb_locator"]

    from app.evaluation_job import list_public_evaluations, show_public_evaluation
    from app.routes.evaluation import evaluation_run_test, evaluation_runs, evaluation_show

    shown = evaluation_show(folder=str(folder))
    assert shown["tests"][0]["signal_id"] == SIGNAL
    assert shown["totals"]["unknown"] == 1
    detail = evaluation_run_test(folder=str(folder), signal_id=SIGNAL)
    assert detail["free"]["verdict"] is None
    listed = evaluation_runs(kb=str(outcome["kb"]))
    assert any(item.get("folder") == str(folder) for item in listed["evaluations"])
    excluded = list_public_evaluations("other.graphml")
    assert all(item.get("folder") != str(folder) for item in excluded["evaluations"])
    assert show_public_evaluation(str(folder))["tests"][0]["set"] == "held-out"

    from ecgpipeline.cli_eval import cmd_evaluate_list, cmd_evaluate_show

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert cmd_evaluate_list(argparse.Namespace(kb=str(outcome["kb"]), json=True)) == 0
    payload = json.loads(buffer.getvalue())
    assert any(item.get("folder") == str(folder) and item["tests"][0]["set"] == "held-out" for item in payload["evaluations"])
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert cmd_evaluate_show(argparse.Namespace(folder=str(folder), json=True)) == 0
    shown_cli = json.loads(buffer.getvalue())
    assert shown_cli["totals"]["unknown"] == 1
    assert shown_cli["tests"][0]["id"]


def test_f4_judge_reads_the_original_trace_and_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _record(datasets, diagnoses=[{"id": "dx", "label": "N"}])
    manifest = _confirm(tmp_path, datasets)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_NamedAlgo(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    seen: list[str] = []

    def client(messages):
        from app.reasoning_judge import JudgeReply

        user = next(item["content"] for item in messages if item.get("role") == "user")
        seen.append(user)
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
        return JudgeReply(text=json.dumps(body), cost_usd=0.1, prompt_tokens=2, completion_tokens=1)

    monkeypatch.setattr("app.evaluation_job.compute_reasoning", lambda **_k: {
        "status": "complete",
        "report": {"markdown": "DO-NOT-USE"},
        "log": {"report": [{"type": "text", "markdown": "REPORT-MARK-77"}]},
        "trace": [
            {"kind": "tool", "content": {"name": "read_referral", "args": {"name": "letter"}}},
            {"kind": "tool_result", "content": {"output": "referral-body"}},
            {"kind": "tool", "content": {"name": "inspect_qrs", "args": {"name": "qrs"}}},
            {"kind": "tool_result", "content": {"output": "qrs-body"}},
        ],
    })
    from app.evaluation_job import JUDGE_CLIENT

    token = JUDGE_CLIENT.set(client)
    try:
        first = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "judge"}])
        second = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "judge", "force": True}])
    finally:
        JUDGE_CLIENT.reset(token)
    assert first["tests"][0]["status"] == "complete", first["tests"][0].get("failure")
    assert second["tests"][0]["status"] == "complete", second["tests"][0].get("failure")
    blob = "\n".join(seen)
    assert "read_referral" in blob and "inspect_qrs" in blob and "REPORT-MARK-77" in blob
    assert "DO-NOT-USE" not in blob
    assert '"name": "note"' not in blob
    logs = []
    for row in (first["tests"][0], second["tests"][0]):
        found = list(Path(row["folder"]).joinpath("work", "judge").rglob("run.jsonl"))
        assert len(found) == 1
        text = found[0].read_text(encoding="utf-8")
        assert "read_referral" in text and "inspect_qrs" in text
        assert '"name": "note"' not in text
        logs.append(found[0])
    assert logs[0] != logs[1]

    from app.evaluation_cost import emit_usage, job_budget
    from app.evaluation_job import judge_selected_reasoning

    def stopped(_messages):
        emit_usage(usd=0.4, model="frozen-judge", prompt_tokens=1, completion_tokens=1, usd_known=True)
        raise CostLimitReached()

    with job_budget(1.0, run_path=tmp_path / "judge-cost"):
        blocked = judge_selected_reasoning(
            signal_id=SIGNAL,
            reasoning_output={
                "status": "complete",
                "log": {"report": [{"type": "text", "markdown": "REPORT-MARK-77"}]},
                "trace": [
                    {"kind": "tool", "content": {"name": "read_referral", "args": {"name": "letter"}}},
                    {"kind": "tool_result", "content": {"output": "referral-body"}},
                ],
            },
            manifest=manifest,
            work=tmp_path / "stopped",
            client=stopped,
        )
    assert blocked["status"] == "stopped_cost_cap"
    assert blocked["usage"]["usd"] == 0.4
    assert blocked["usage"]["calls"] == 1

    def invalid(messages):
        from app.reasoning_judge import JudgeReply

        return JudgeReply(text="not json", cost_usd=0.2, prompt_tokens=1, completion_tokens=1)

    from app.evaluation_cost import job_budget

    with job_budget(10, run_path=tmp_path / "invalid-budget"):
        unscored = judge_selected_reasoning(
            signal_id=SIGNAL,
            reasoning_output={
                "status": "complete",
                "log": {"report": [{"type": "text", "markdown": "REPORT-MARK-77"}]},
                "trace": [
                    {"kind": "tool", "content": {"name": "read_referral", "args": {"name": "letter"}}},
                    {"kind": "tool_result", "content": {"output": "referral-body"}},
                ],
            },
            manifest=manifest,
            work=tmp_path / "invalid",
            client=invalid,
        )
    assert unscored["status"] == "incomplete"
    assert unscored["usage"]["usd"] not in {None, 0}
    assert unscored["usage"]["calls"] not in {None, 0}


def test_f5_factories_usage_and_budget_use_the_captured_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_cost import bind_paid_llm, job_budget, usage_since
    from app.evaluation_job import _FROZEN_TRANSPORT
    from app.reasoning_judge import build_judge_client
    from app.reasoning_service import _llm_for_run
    from ecgpipeline.llm_settings import LlmConnection
    from evaluation.setup import effective_config_digest
    from app.evaluation_cost import load_rows

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _record(datasets, diagnoses=[{"id": "dx", "label": "N"}])
    manifest = _confirm(tmp_path, datasets)
    assert manifest["captured_config"]["preclose"]["enabled"] is False
    same = dict(manifest)
    drifted = dict(manifest["captured_config"])
    drifted["preclose"] = dict(drifted["preclose"])
    drifted["preclose"]["min_beats"] = 99
    same["captured_config"] = drifted
    assert effective_config_digest(same) == effective_config_digest(manifest)
    moved = dict(manifest)
    moved["transport"] = dict(manifest["transport"])
    moved["transport"]["diagnosis_reasoning"] = dict(manifest["transport"]["diagnosis_reasoning"])
    moved["transport"]["diagnosis_reasoning"]["model"] = "other-model"
    assert effective_config_digest(moved) != effective_config_digest(manifest)

    seen: list[tuple] = []
    probed = {"done": False}

    def chat(use_case, model=None, provider=None, base_url=None, **_k):
        seen.append((use_case, provider, base_url, model))
        if not probed["done"] and use_case == "patient_assignment":
            probed["done"] = True
            _llm_for_run()
            build_judge_client()
        return _mapper()

    def live(use_case):
        return LlmConnection(use_case, "live-provider", "live-model", "http://live.example", "secret", False)

    monkeypatch.setattr("ecgpipeline.llm_settings.connection_for", live)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_NamedAlgo(), name))
    outcome = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert outcome["tests"][0]["status"] == "complete", outcome["tests"][0].get("failure")
    frozen_reason = manifest["transport"]["diagnosis_reasoning"]
    frozen_judge = manifest["transport"]["reasoning_judge"]
    assert ("diagnosis_reasoning", frozen_reason["provider"], frozen_reason["base_url"], frozen_reason["model"]) in seen
    assert ("reasoning_judge", frozen_judge["provider"], frozen_judge["base_url"], frozen_judge["model"]) in seen
    assert all(model != "live-model" for _use, _provider, _base, model in seen)
    assert _FROZEN_TRANSPORT.get() is None

    def _metered(responses, cost, boom_at=None):
        from typing import ClassVar

        class Metered(ScriptedChatModel):
            n: ClassVar[int] = 0

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                Metered.n += 1
                if boom_at is not None and Metered.n > boom_at:
                    raise RuntimeError("post-call failure")
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                message = result.generations[0].message
                usage = {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}
                if cost is not None:
                    usage["cost"] = cost
                message.usage_metadata = usage
                meta = dict(getattr(message, "response_metadata", None) or {})
                token_usage = dict(meta.get("token_usage") or {})
                if cost is None:
                    token_usage.pop("cost", None)
                else:
                    token_usage["cost"] = cost
                meta["token_usage"] = token_usage
                message.response_metadata = meta
                return result

        return Metered(responses=responses)

    sink = tmp_path / "budget"
    with job_budget(0.15, run_path=sink):
        model = bind_paid_llm(_metered([ai_stop("one"), ai_stop("two")], 0.2))
        model.invoke("one")
        with pytest.raises(CostLimitReached):
            model.invoke("two")
    rows = load_rows(sink)
    assert len(rows) == 1
    spent = usage_since(sink, 0)
    assert spent["calls"] == 1
    assert spent["usd"] == pytest.approx(0.2)

    unknown = tmp_path / "unknown"
    with job_budget(1.0, run_path=unknown):
        model = bind_paid_llm(_metered([ai_stop("plain")], None))
        model.invoke("plain")
        reported = usage_since(unknown, 0)
    assert reported["calls"] == 1
    assert reported["usd"] is None
    assert reported["usd_known"] is False

    monkeypatch.setattr(
        "ecgpipeline.llm_settings.chat_openai",
        lambda *_a, **_k: _metered([
            ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
            ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
            ai_stop("done"),
        ], 0.1, boom_at=2),
    )
    (datasets / "synth" / "records" / "rec1" / "context.txt").write_text(QUOTE + "\nextra fact", encoding="utf-8")
    failed = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules", "force": True}])
    assert failed["tests"][0]["status"] == "incomplete"
    usage = failed["tests"][0]["usage"]
    assert usage["calls"] == 2
    assert usage["usd"] == pytest.approx(0.2)
    assert usage["usd_known"] is True


def test_f6_mapping_integrity_recomputes_context_and_overall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.mapping_service import run_patient_mapping
    from app.patient_assignment import leaf_patient_nodes
    from mapping.projection import artifact_is_intact

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _record(datasets, diagnoses=[{"id": "dx", "label": "N"}])
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper("context.txt"))
    from app.evaluation_cost import job_budget

    documents = [{"name": "context.txt", "text": QUOTE}]
    nodes = leaf_patient_nodes(graph / "demo.graphml")
    with job_budget(1.0, run_path=tmp_path / "map-cost"):
        first = run_patient_mapping(documents, nodes, model="frozen-map", graph_path="demo.graphml", signal_id=SIGNAL)
    assert first["status"] == "complete"
    assert artifact_is_intact(first)
    stored = next((tmp_path / "artifacts").rglob("*.json"))
    original = stored.read_text(encoding="utf-8")

    def _tamper(field: str, value) -> None:
        payload = json.loads(original)
        payload[field] = value
        stored.write_text(json.dumps(payload), encoding="utf-8")

    _tamper("notes", [{"note_id": "n1", "text": "tampered-note", "quotes": [], "spans": []}])
    assert artifact_is_intact(json.loads(stored.read_text(encoding="utf-8"))) is False
    missed = run_patient_mapping(documents, nodes, model="frozen-map", graph_path="demo.graphml", signal_id=SIGNAL)
    assert missed.get("cache_hit") is not True
    assert missed["status"] != "complete"
    assert "tampered-note" not in json.dumps(missed)

    _tamper("resolutions", [{"choice": "tampered-resolution"}])
    assert artifact_is_intact(json.loads(stored.read_text(encoding="utf-8"))) is False
    _tamper("note_verdicts", [{"note_id": "n1", "verdict": "tampered-verdict"}])
    assert artifact_is_intact(json.loads(stored.read_text(encoding="utf-8"))) is False
    stored.write_text(original, encoding="utf-8")
    with job_budget(1.0, run_path=tmp_path / "map-reload"):
        again = run_patient_mapping(documents, nodes, model="frozen-map", graph_path="demo.graphml", signal_id=SIGNAL)
    assert again.get("cache_hit") is True
    assert again["new_spend"]["usd"] == 0.0
    assert again["new_spend"]["calls"] == 0


def test_x1_two_records_stay_in_the_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse
    import io
    import json
    from contextlib import redirect_stdout

    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _record(datasets, diagnoses=[{"id": "dx", "label": "N"}])
    second = datasets / "synth" / "records" / "rec2"
    second.mkdir(parents=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nrec1\nrec2\n", encoding="utf-8")
    np.save(second / "signal.npy", _spike(height=0.4))
    (second / "label.json").write_text(_label(500, LEADS, [{"id": "dx", "label": "N"}]).replace('"rec1"', '"rec2"'), encoding="utf-8")
    (second / "context.txt").write_text(QUOTE, encoding="utf-8")
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], ["rec2"])
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator="GroundTruthLudb",
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1", "dataset:synth/rec2"],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_NamedAlgo(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    outcome = _run(tmp_path, manifest, [
        {"signal_id": "dataset:synth/rec1", "step": "rules"},
        {"signal_id": "dataset:synth/rec2", "step": "rules"},
    ])
    ids = [row["signal_id"] for row in outcome["tests"]]
    assert ids == ["dataset:synth/rec1", "dataset:synth/rec2"]
    assert [row["set"] for row in outcome["tests"]] == ["tune", "held-out"]
    assert outcome["totals"]["tests"] == 2
    from app.routes.evaluation import evaluation_show
    from ecgpipeline.cli_eval import cmd_evaluate_show

    shown = evaluation_show(folder=outcome["folder"])
    assert [row["signal_id"] for row in shown["tests"]] == ids
    assert shown["totals"]["tests"] == outcome["totals"]["tests"]
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert cmd_evaluate_show(argparse.Namespace(folder=outcome["folder"], json=True)) == 0
    cli = json.loads(buffer.getvalue())
    assert [row["signal_id"] for row in cli["tests"]] == ids
    assert cli["totals"]["tests"] == 2
    assert cli["totals"]["free_pass"] == outcome["totals"]["free_pass"]


def test_label_rescore_reaches_the_public_rules_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    record = _record(datasets, diagnoses=[{"id": "dx", "label": "N"}])
    manifest = _confirm(tmp_path, datasets)
    algo = _NamedAlgo()
    chats: list[str] = []
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (algo, name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: chats.append("call") or _mapper())
    first = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert first["tests"][0]["status"] == "complete", first["tests"][0].get("failure")
    (record / "label.json").write_text(_label(500, LEADS, [{"id": "dx", "label": "Other"}]), encoding="utf-8")
    changed = _status(tmp_path, manifest)
    assert changed["row"]["delineation"] == "done"
    assert changed["row"]["rules"] == "done"
    assert changed["row"]["scores"] == "done"
    rules_plan = next(cell for cell in changed["plan"]["cells"] if cell["step"] == "rules")
    assert rules_plan["action"] == "done"
    calls = algo.calls
    sent = len(chats)
    rescored = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert rescored["tests"][0]["status"] == "complete", rescored["tests"][0].get("failure")
    assert algo.calls == calls
    assert len(chats) == sent

    bare = datasets / "synth" / "records" / "rec1" / "label.json"
    bare.write_text(_label(500, LEADS, None), encoding="utf-8")
    pending = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert pending["tests"][0]["free"]["verdict"] is None
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json, write_json
    from evaluation.attempt_store import record_dir

    attempt = record_dir(
        GENERATED_ROOT / "evaluation_setups", manifest["setup_digest"],
        dataset_namespace="synth", record_id=SIGNAL,
    )
    selected = read_json(attempt / "index.json")
    result_path = attempt / "attempts" / selected["selected_attempt"] / "result.json"
    payload = read_json(result_path)
    payload["result"]["stages"]["scores"]["output"].pop("label_fingerprint", None)
    write_json(result_path, payload)
    bare.write_text(_label(500, LEADS, [{"id": "dx", "label": "N"}]), encoding="utf-8")
    appeared = _status(tmp_path, manifest)
    assert appeared["row"]["rules"] == "done"
    assert appeared["row"]["scores"] == "done"
    assert appeared["row"]["delineation"] == "done"
    assert next(cell for cell in appeared["plan"]["cells"] if cell["step"] == "rules")["action"] == "done"
    calls = algo.calls
    scored = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert scored["tests"][0]["free"]["verdict"] in {"pass", "fail"}
    assert algo.calls == calls


def test_public_cost_uses_attempt_usage_and_the_kb_subtypes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _record(datasets, diagnoses=[{"id": "1", "label": "Parent"}])
    import networkx as nx
    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    graph = tmp_path / "graphs"
    graph.mkdir()
    built = nx.DiGraph()
    built.add_node("age", type="Patient", datatype="number", Name="Age")
    built.add_node("Child", type="Diagnosis")
    built.add_node("Parent", type="Diagnosis")
    built.add_edge("Child", "Parent", relationship="subtype_of")
    nx.write_graphml(built, graph / "demo.graphml")
    features = graph / "ecg_features"
    features.mkdir()
    (features / "age.py").write_text("VALUE = 1\n", encoding="utf-8")
    saved = save_split("synth", ["rec1"], [])
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator="GroundTruthLudb",
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[SIGNAL],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_NamedAlgo(), name))

    def _metered(cost):
        from typing import ClassVar

        class Metered(ScriptedChatModel):
            n: ClassVar[int] = 0

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                message = result.generations[0].message
                # Earlier calls in a no-cost script are priced so the job can finish.
                # The last call omits the charge, which stays unknown and stops the budget.
                this_cost = cost
                if cost is None and self.cursor < len(self.responses):
                    this_cost = 0.01
                usage = {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}
                if this_cost is not None:
                    usage["cost"] = this_cost
                message.usage_metadata = usage
                meta = dict(getattr(message, "response_metadata", None) or {})
                token_usage = dict(meta.get("token_usage") or {})
                llm_output = getattr(result, "llm_output", None) or {}
                output_usage = llm_output.get("token_usage") if isinstance(llm_output, dict) else None
                if this_cost is None:
                    token_usage.pop("cost", None)
                    if isinstance(output_usage, dict):
                        output_usage.pop("cost", None)
                else:
                    token_usage["cost"] = this_cost
                    if isinstance(output_usage, dict):
                        output_usage["cost"] = this_cost
                meta["token_usage"] = token_usage
                message.response_metadata = meta
                return result

        return Metered(responses=[
            ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
            ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
            ai_stop("done"),
        ])

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _metered(0.1))
    monkeypatch.setattr("app.evaluation_job.compute_rules", lambda **_k: {
        "status": "complete",
        "diagnosis_ranking": [{"name": "Child", "active": True, "citations": ["rule"]}],
        "rules": {"visualization": [{"rule_name": "ChildRule", "satisfied": True, "resulting_diagnoses": ["Child"]}]},
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
    })
    outcome = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    row = outcome["tests"][0]
    assert row["status"] == "complete", row.get("failure")
    assert row["free"]["verdict"] == "pass"
    assert outcome["totals"]["cost_usd"] == row["usage"]["usd"]
    assert outcome["totals"]["cost_usd"] > 0
    assert outcome["totals"]["free_diagnosis"]["semi_as_match"]["true_called"] == 1

    (datasets / "synth" / "records" / "rec1" / "context.txt").write_text(QUOTE + "\nextra", encoding="utf-8")
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _metered(None))
    unknown = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "rules"}])
    assert unknown["tests"][0]["usage"]["usd_known"] is False
    assert unknown["totals"]["cost_usd"] is None


def test_detail_keeps_the_report_trace_and_the_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup
    from app.routes.evaluation import evaluation_run_test, evaluation_show
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _record(datasets, diagnoses=[{"id": "dx", "label": "N"}])
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", [], ["rec1"])
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator="GroundTruthLudb",
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[SIGNAL],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_NamedAlgo(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    monkeypatch.setattr("app.evaluation_job.compute_reasoning", lambda **_k: {
        "status": "complete",
        "log": {"report": [{"type": "text", "markdown": "REPORT-MARK-77"}]},
        "trace": [
            {"kind": "tool", "content": {"name": "read_referral", "args": {"name": "letter"}}},
            {"kind": "tool_result", "content": {"output": "referral-body"}},
        ],
    })
    outcome = _run(tmp_path, manifest, [{"signal_id": SIGNAL, "step": "reasoning"}])
    assert outcome["tests"][0]["status"] == "complete", outcome["tests"][0].get("failure")
    detail = evaluation_run_test(folder=outcome["folder"], signal_id=SIGNAL)
    assert detail["report"]["report"] == "REPORT-MARK-77"
    assert "read_referral" in detail["log"]
    opened = evaluation_show(folder=outcome["tests"][0]["folder"])
    assert opened["tests"][0]["set"] == "held-out"

