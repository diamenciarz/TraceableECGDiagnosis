"""STA-7 V1 and the recording conditions, scripted at the HTTP transport."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

PRICES = {
    "fetched_at": "2026-01-01T00:00:00+00:00",
    "openai/gpt-test": {
        "p_in": 0.0,
        "p_out": 0.0005,
        "max_completion_tokens": 1000,
        "fetched_at": "2026-01-01T00:00:00+00:00",
        "reasoning": None,
        "max_tokens_affects_reasoning": False,
    },
}


def _httpx():
    import openai

    for name in ("httpx2", "httpx"):
        candidate = __import__(name)
        if issubclass(openai.DefaultHttpxClient, candidate.Client):
            return candidate
    raise RuntimeError("hooked client is not an httpx client")


def _completion(message: dict, *, cost: float = 0.01) -> dict:
    return {
        "id": "chatcmpl-scripted",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-test",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop" if "tool_calls" not in message else "tool_calls"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12, "cost": cost},
    }


def _completion_without_provider_cost(message: dict) -> dict:
    payload = _completion(message, cost=0.01)
    usage = dict(payload["usage"])
    usage.pop("cost", None)
    payload["usage"] = usage
    return payload


def _tool(name: str, arguments: dict, call_id: str) -> dict:
    return _completion({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    })


def _stop() -> dict:
    return _completion({"role": "assistant", "content": "done"})


def _ids(body: dict) -> list[str]:
    text = json.dumps(body.get("messages") or [])
    if "id: " not in text:
        return []
    found: list[str] = []
    for part in text.split("id: ")[1:]:
        token = part.split()[0].strip("\\\"',")
        if token and token not in found:
            found.append(token)
    return found


def _v1_handler(module, captured: list[bytes]):
    def handler(request):
        captured.append(bytes(request.content))
        body = json.loads(request.content)
        messages = [item for item in (body.get("messages") or []) if isinstance(item, dict)]
        tool_msgs = [item for item in messages if item.get("role") == "tool"]
        if any(item.get("name") == "finish" or str(item.get("content")) == "done" for item in tool_msgs):
            return module.Response(200, json=_stop())
        user = next((item for item in messages if item.get("role") == "user"), {})
        ids = _ids({"messages": [user]})
        midpoint = len(ids) // 2
        left, right = ids[:midpoint], ids[midpoint:]
        done = len(tool_msgs)
        if not left or done >= len(left) or done >= len(right):
            return module.Response(200, json=_tool("finish", {}, f"call-finish-{done}"))
        return module.Response(200, json=_tool(
            "record_match",
            {"action": "match", "a": left[done], "b": right[done], "reason": "same"},
            f"call-match-{done}",
        ))

    return handler


def _prepare(monkeypatch, tmp_path: Path):
    import app.evaluation_cost as cost
    import ecgpipeline.paths as paths

    monkeypatch.setenv("API_KEY", "scripted")
    monkeypatch.setattr(paths, "GENERATED_ROOT", tmp_path)
    monkeypatch.setattr("app.diagnosis_match_cache.CACHE_DIR", tmp_path / "diagnosis_match_cache")
    cost._PRICE_CACHE.clear()

    def fetch(url: str, key: str, timeout: float = 20) -> dict:
        del url, key, timeout
        return {
            "data": [{
                "id": "openai/gpt-test",
                "name": "openai/gpt-test",
                "pricing": {"prompt": "0", "completion": "0.0005"},
                "architecture": {"output_modalities": ["text"]},
                "top_provider": {"max_completion_tokens": 1000},
            }]
        }

    monkeypatch.setattr("ecgpipeline.llm_settings.catalog_get_json", fetch)


def test_v1_matches_through_the_seam_and_does_not_write_the_earlier_cache(monkeypatch, tmp_path: Path) -> None:
    from app.builder_service import match_builder_diagnoses
    from ecgpipeline.llm_recording import read_recording
    from ecgpipeline.llm_settings import override_use_case_models
    from ecgpipeline.paid_attempt import override_transport

    _prepare(monkeypatch, tmp_path)
    from graph_building.GraphBuilder import GraphBuilder
    from graph_building.paths import RUN_DIR
    from graph_building.run_state import RunState, discard_run_state, persist_run
    from tests.graph_building.span_factory import quotes

    source = "ECG_Emergency_Decision_Making/V1/1"
    left_builder = GraphBuilder()
    right_builder = GraphBuilder()
    left_builder.define_diagnosis_node("alpha", "a rhythm", [source], quote=quotes(left_builder, {source: "alpha"}), Name="Alpha")
    right_builder.define_diagnosis_node("beta", "a rhythm", [source], quote=quotes(right_builder, {source: "beta"}), Name="Beta")
    run_a = RUN_DIR / "_sta7_v1_a"
    run_b = RUN_DIR / "_sta7_v1_b"
    run_a.mkdir(parents=True, exist_ok=True)
    run_b.mkdir(parents=True, exist_ok=True)
    for folder, builder in ((run_a, left_builder), (run_b, right_builder)):
        state = RunState.load(folder)
        state.attach_graph(builder)
        persist_run(folder)
        discard_run_state(folder)
    path_a = Path("_sta7_v1_a/Graph.graphml")
    path_b = Path("_sta7_v1_b/Graph.graphml")
    module = _httpx()
    captured: list[bytes] = []
    try:
        with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
            with override_transport(lambda sync: module.MockTransport(_v1_handler(module, captured))):
                report = match_builder_diagnoses(
                    str(path_a),
                    str(path_b),
                    matcher="kb_matching-V1",
                    cost_limit_usd=2,
                )
    finally:
        import shutil
        shutil.rmtree(run_a, ignore_errors=True)
        shutil.rmtree(run_b, ignore_errors=True)
    assert report.get("status") != "incomplete", report
    cache = list((tmp_path / "diagnosis_match_cache").glob("*.json")) if (tmp_path / "diagnosis_match_cache").exists() else []
    assert cache == []
    assert list((tmp_path / "kb_match_cache").glob("*.json"))
    recording = read_recording(Path(report["recording"]))
    assert recording
    assert all(line.get("worker_id") for line in recording)
    request = next(line for line in recording if line["kind"] == "request")
    sent = next(line for line in recording if line["kind"] == "sent" and line["attempt_id"] == request["attempt_id"])
    raw = base64.b64decode(sent["body_b64"])
    assert raw == captured[0]
    assert sent["body_sha256"]
    body = json.loads(raw)
    assert body.get("cache_control", {}).get("type") == "ephemeral"
    assert "extra_body" not in body
    extra = (request.get("payload") or {}).get("extra_body") or {}
    assert extra.get("cache_control", {}).get("type") == "ephemeral"


def test_v1_compare_stops_after_an_unknown_cost_row(monkeypatch, tmp_path: Path) -> None:
    """R4-1: when the provider omits usage.cost, the next V1 send is refused."""
    from app.builder_service import match_builder_diagnoses
    from app.evaluation_cost import load_rows
    from ecgpipeline.llm_settings import override_use_case_models
    from ecgpipeline.paid_attempt import override_transport

    _prepare(monkeypatch, tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr("app.builder_service.RUNS_DIR", runs)
    monkeypatch.setattr("graph_building.paths.RUN_DIR", runs)
    from graph_building.GraphBuilder import GraphBuilder
    from graph_building.run_state import RunState, discard_run_state, persist_run
    from tests.graph_building.span_factory import quotes

    source = "ECG_Emergency_Decision_Making/V1/1"
    left_builder = GraphBuilder()
    right_builder = GraphBuilder()
    left_builder.define_diagnosis_node("alpha", "a rhythm", [source], quote=quotes(left_builder, {source: "alpha"}), Name="Alpha")
    right_builder.define_diagnosis_node("beta", "a rhythm", [source], quote=quotes(right_builder, {source: "beta"}), Name="Beta")
    run_a = runs / "_sta7_unknown_a"
    run_b = runs / "_sta7_unknown_b"
    for folder, builder in ((run_a, left_builder), (run_b, right_builder)):
        folder.mkdir(parents=True, exist_ok=True)
        state = RunState.load(folder)
        state.attach_graph(builder)
        persist_run(folder)
        discard_run_state(folder)
    module = _httpx()
    sends = {"n": 0}

    def _handler(request):
        sends["n"] += 1
        body = json.loads(request.content)
        messages = [item for item in (body.get("messages") or []) if isinstance(item, dict)]
        tool_msgs = [item for item in messages if item.get("role") == "tool"]
        if any(item.get("name") == "finish" or str(item.get("content")) == "done" for item in tool_msgs):
            return module.Response(200, json=_completion_without_provider_cost({"role": "assistant", "content": "done"}))
        user = next((item for item in messages if item.get("role") == "user"), {})
        ids = _ids({"messages": [user]})
        midpoint = len(ids) // 2
        left, right = ids[:midpoint], ids[midpoint:]
        done = len(tool_msgs)
        if not left or done >= len(left) or done >= len(right):
            return module.Response(
                200,
                json=_completion_without_provider_cost(
                    _tool("finish", {}, f"call-finish-{done}")["choices"][0]["message"],
                ),
            )
        tool = _tool(
            "record_match",
            {"action": "match", "a": left[done], "b": right[done], "reason": "same"},
            f"call-match-{done}",
        )
        return module.Response(200, json=_completion_without_provider_cost(tool["choices"][0]["message"]))

    with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
        with override_transport(lambda sync: module.MockTransport(_handler)):
            report = match_builder_diagnoses(
                "_sta7_unknown_a/Graph.graphml",
                "_sta7_unknown_b/Graph.graphml",
                matcher="kb_matching-V1",
                cost_limit_usd=1,
            )
    rows = load_rows(Path(report["recording"]).parent)
    assert sends["n"] == 1
    assert len(rows) == 1
    assert rows[0].get("usd_known") is False


def test_v1_compare_wiring_ledgers_one_row_per_send(monkeypatch, tmp_path: Path) -> None:
    """The builder's V1 compare path writes one ledger row per send, at the provider cost."""
    from app.builder_service import match_builder_diagnoses
    from app.evaluation_cost import load_rows
    from ecgpipeline.llm_settings import override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from run_records.money import sum_row_cost_usd

    _prepare(monkeypatch, tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr("app.builder_service.RUNS_DIR", runs)
    monkeypatch.setattr("graph_building.paths.RUN_DIR", runs)
    from graph_building.GraphBuilder import GraphBuilder
    from graph_building.run_state import RunState, discard_run_state, persist_run
    from tests.graph_building.span_factory import quotes

    source = "ECG_Emergency_Decision_Making/V1/1"
    left_builder = GraphBuilder()
    right_builder = GraphBuilder()
    left_builder.define_diagnosis_node("alpha", "a rhythm", [source], quote=quotes(left_builder, {source: "alpha"}), Name="Alpha")
    right_builder.define_diagnosis_node("beta", "a rhythm", [source], quote=quotes(right_builder, {source: "beta"}), Name="Beta")
    run_a = runs / "_sta7_rows_a"
    run_b = runs / "_sta7_rows_b"
    for folder, builder in ((run_a, left_builder), (run_b, right_builder)):
        folder.mkdir(parents=True, exist_ok=True)
        state = RunState.load(folder)
        state.attach_graph(builder)
        persist_run(folder)
        discard_run_state(folder)
    module = _httpx()
    captured: list[bytes] = []
    sends = {"n": 0}
    inner = _v1_handler(module, captured)

    def counting(request):
        sends["n"] += 1
        return inner(request)

    with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
        with override_transport(lambda sync: module.MockTransport(counting)):
            report = match_builder_diagnoses(
                "_sta7_rows_a/Graph.graphml",
                "_sta7_rows_b/Graph.graphml",
                matcher="kb_matching-V1",
                cost_limit_usd=5,
            )
    assert report.get("status") != "incomplete", report
    rows = load_rows(Path(report["recording"]).parent)
    assert sends["n"] > 0
    assert len(rows) == sends["n"]
    assert sum_row_cost_usd(rows) == pytest.approx(sends["n"] * 0.01)


def test_recording_connect_unusable_body_and_503(monkeypatch, tmp_path: Path) -> None:
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import job_budget
    from ecgpipeline.llm_recording import read_recording, record_model_io
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from app.evaluation_cost import bind_paid_llm

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    path = tmp_path / "recording.jsonl"

    def connect_then_ok(request):
        connect_then_ok.n += 1
        if connect_then_ok.n == 1:
            raise module.ConnectError("refused")
        return module.Response(200, json=_stop())

    connect_then_ok.n = 0
    with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
        with job_budget(2, run_path=tmp_path, prices=PRICES):
            with record_model_io(path):
                with override_transport(lambda sync: module.MockTransport(connect_then_ok)):
                    bind_paid_llm(chat_openai("diagnosis_matching", max_retries=2)).invoke([HumanMessage(content="hi")])
    lines = read_recording(path)
    requests = [line for line in lines if line["kind"] == "request"]
    assert len(requests) >= 2
    assert requests[0]["attempt_id"] != requests[1]["attempt_id"]
    error = next(line for line in lines if line["kind"] == "error")
    assert error["sent"] is False, error
    assert any(line["kind"] == "sent" and line["attempt_id"] == requests[0]["attempt_id"] for line in lines)

    path.unlink()
    state = {"n": 0}

    def bad_then_good(request):
        state["n"] += 1
        if state["n"] == 1:
            return module.Response(200, content=b"not-json", headers={"content-type": "application/json"})
        return module.Response(200, json=_stop())

    with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
        with job_budget(2, run_path=tmp_path / "body", prices=PRICES):
            with record_model_io(path):
                with override_transport(lambda sync: module.MockTransport(bad_then_good)):
                    bind_paid_llm(chat_openai("diagnosis_matching", max_retries=0)).invoke([HumanMessage(content="hi")])
    body_lines = [line for line in read_recording(path) if line["kind"] == "request"]
    assert [line["attempt_index"] for line in body_lines] == [1, 2]
    assert body_lines[0]["invoke_id"] == body_lines[1]["invoke_id"]

    path.unlink()
    state["n"] = 0

    def unavailable_then_ok(request):
        state["n"] += 1
        if state["n"] == 1:
            return module.Response(503, json={"error": {"message": "unavailable", "code": 503}})
        return module.Response(200, json=_stop())

    with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
        with job_budget(2, run_path=tmp_path / "status", prices=PRICES):
            with record_model_io(path):
                with override_transport(lambda sync: module.MockTransport(unavailable_then_ok)):
                    bind_paid_llm(chat_openai("diagnosis_matching", max_retries=2)).invoke([HumanMessage(content="hi")])
    status_lines = [line for line in read_recording(path) if line["kind"] == "request"]
    assert len(status_lines) == 2


def test_v1_four_workers_record_complete_attempts(monkeypatch, tmp_path: Path) -> None:
    import importlib.util

    from ecgpipeline.llm_recording import read_recording
    from ecgpipeline.llm_settings import override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from app.evaluation_cost import phase_run_budget

    _prepare(monkeypatch, tmp_path)
    path = Path(__file__).resolve().parents[1] / "data" / "kb_matching_agents" / "V1" / "run.py"
    spec = importlib.util.spec_from_file_location("kb_matching_v1_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    packet = {
        "open_a": [
            {"id": f"a{i}", "name": f"A{i}", "description": "", "rules": [{"id": f"ra{i}", "formula": f"x > {i}", "text": ""}]}
            for i in range(4)
        ],
        "open_b": [
            {"id": f"b{i}", "name": f"B{i}", "description": "", "rules": [{"id": f"rb{i}", "formula": f"x > {i+1}", "text": ""}]}
            for i in range(4)
        ],
    }
    http = _httpx()
    captured: list[bytes] = []
    recording = tmp_path / "recording.jsonl"
    from ecgpipeline.llm_recording import record_model_io

    with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
        # Each call now charges. Four workers hold 4 × $0.50 = $2.00 at once, so
        # the cap has to cover that hold plus the provider cost of the loop.
        with phase_run_budget("kb_compare", tmp_path / "run", requested=5):
            with record_model_io(recording):
                with override_transport(lambda sync: http.MockTransport(_v1_handler(http, captured))):
                    result = module.run(packet, run_root=tmp_path / "run")
    assert result["status"] == "complete", result
    assert len(result["rules"]) == 4
    lines = read_recording(recording)
    assert lines
    assert all("worker_id" in line and line["worker_id"] for line in lines)
    by_attempt: dict[str, set[str]] = {}
    for line in lines:
        by_attempt.setdefault(line["attempt_id"], set()).add(line["kind"])
    for kinds in by_attempt.values():
        assert "request" in kinds
        assert "sent" in kinds or "error" in kinds
        assert "response" in kinds or "error" in kinds
