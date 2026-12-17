"""STA-296 AC11-AC18 on the real job and the real client. Only the HTTP transport is scripted."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

QUOTE = "Age is 70 years."
STEP = json.dumps({
    "efficiency": "efficient",
    "efficiency_reason": "direct",
    "factuality": "factual",
    "factuality_reason": "quoted",
})
TRACE = json.dumps({"completeness": "complete", "completeness_reason": "done"})


def _foundation():
    path = Path(__file__).with_name("test_sta375_foundation.py")
    spec = importlib.util.spec_from_file_location("sta375_ac", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _httpx():
    import openai

    for name in ("httpx2", "httpx"):
        candidate = __import__(name)
        if issubclass(openai.DefaultHttpxClient, candidate.Client):
            return candidate
    raise RuntimeError("hooked client is not an httpx client")


def _priced_row(model_id: str, *, prompt: str = "0", completion: str = "0.0005") -> dict:
    return {
        "id": model_id,
        "pricing": {"prompt": prompt, "completion": completion},
        "architecture": {"output_modalities": ["text"]},
        "top_provider": {"max_completion_tokens": 1000},
    }


def _install_prices(monkeypatch: pytest.MonkeyPatch, *model_ids: str) -> None:
    rows = [_priced_row(model_id) for model_id in model_ids]

    def fetch(url, key, timeout=20):
        del url, key, timeout
        return {"data": rows}

    monkeypatch.setenv("API_KEY", "scripted")
    monkeypatch.setattr("ecgpipeline.llm_settings.catalog_get_json", fetch)
    import app.evaluation_cost as cost

    cost._PRICE_CACHE.clear()


def _completion(message: dict, *, cost: float = 0.30) -> dict:
    return {
        "id": "chatcmpl-scripted",
        "object": "chat.completion",
        "created": 0,
        "model": "frozen-map",
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": cost},
    }


def _tool(name: str, arguments: dict, *, call_id: str) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }


def _body(request) -> str:
    raw = request.content or b""
    return raw.decode("utf-8", errors="replace")


def _mapping_reply(body: str, calls: list[str]) -> dict:
    # The mapping worker only sees the SPEND-SIX marker after its (new, item 1)
    # page read, so the marker keeps steering the judge replies only.
    spend = "SPEND-SIX" in body and "read_document" not in _request_tool_names(body)
    if "read_document" not in calls and "read_document" in _request_tool_names(body):
        # Item 1: a mapping worker that did not read the page fails loud.
        return _tool("read_document", {"doc": "context", "page": 1}, call_id=f"read-{len(calls)}")
    if "submit_value" not in calls:
        return _tool("submit_value", {
            "node": "age",
            "value": 70,
            "polarity": "asserted",
            "quotes": [QUOTE],
        }, call_id=f"submit-{len(calls)}")
    if spend and "read_document" not in calls:
        return _tool("read_document", {"doc": "context.txt", "page": 1}, call_id=f"read-{len(calls)}")
    if spend and "record_lab" not in calls:
        return _tool("record_lab", {"name": "note", "value": "x"}, call_id=f"lab-{len(calls)}")
    return {"role": "assistant", "content": "finished"}


def meaning_search(case: dict, query: str, cache_dir: Path) -> str:
    """Embedding search over a case's context documents.

    Item 6 retired the qualifier ``search_context`` tool, so the embedding gate
    (reserve, refuse near the cap, refuse an unknown price) is driven through the
    same ``meaning_match`` + default embedder the builder search still uses.
    A refusal comes back as ``meaning_refused`` on a keyword-less passage hit.
    """
    from langchain_core.documents import Document

    from graph_building.cost import CostLimitReached
    from graph_building.search import meaning_match
    from graph_building.section_index import build_default_embedder

    rows = ((case.get("reads") or {}).get("documents") or {}).values()
    documents = [
        Document(
            page_content=str(row.get("text") or ""),
            metadata={
                "doc": str(row.get("name") or ""),
                "source_id": str(row.get("name") or ""),
                "file_name": str(row.get("name") or ""),
                "version": "",
                "index": index,
            },
        )
        for index, row in enumerate(rows)
    ]
    try:
        hits = meaning_match(query, documents, build_default_embedder(), top_k=5, cache_dir=cache_dir)
        found = [{"doc": hit.document.metadata.get("doc"), "snippet": hit.document.page_content} for hit in hits]
    except CostLimitReached as exc:
        flag = "price_unknown" if type(exc).__name__ == "PriceUnknown" else "cost_limit"
        found = [
            {"doc": doc.metadata["doc"], "snippet": doc.page_content, "meaning_refused": flag} for doc in documents
        ]
    return json.dumps({"hits": found, "mode": "meaning"})


def _user_text(body: str) -> str:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return body
    parts = []
    for message in payload.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "user":
            parts.append(str(message.get("content") or ""))
    return "\n".join(parts)


_REASONING_USD = 0.02


def _request_tool_names(body: str) -> set[str]:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return set()
    names: set[str] = set()
    for tool in payload.get("tools") or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and function.get("name"):
            names.add(str(function["name"]))
    return names


def _reasoning_message(body: str) -> dict:
    """One priced reply that finishes whichever reasoning phase asked."""
    names = _request_tool_names(body)
    done = _calls_before(body)
    if "finish_signal_check" in names and "finish_signal_check" not in done:
        return _tool("finish_signal_check", {"summary": "No fiducial edits."}, call_id="sig-finish")
    if "finish_tabs" in names and "finish_tabs" not in done:
        return _tool("finish_tabs", {}, call_id="tabs-finish")
    if "return_condition" in names and "return_condition" not in done:
        return _tool(
            "return_condition",
            {"applies": False, "reason": "The note does not say so."},
            call_id="qual-return",
        )
    if "submit_report" in names:
        written = sum(1 for name in done if name == "write_report")
        if written < 1:
            return _tool(
                "write_report",
                {"section": "findings", "markdown": "No acute finding."},
                call_id="rep-findings",
            )
        if written < 2:
            return _tool(
                "write_report",
                {"section": "conclusion", "markdown": "No acute finding."},
                call_id="rep-conclusion",
            )
        if "submit_report" not in done:
            return _tool("submit_report", {}, call_id="rep-submit")
    return {"role": "assistant", "content": "done"}


def _reply(body: str, calls: list[str], *, cost: float = 0.30) -> dict:
    asked = _user_text(body)
    if "Request: trace" in asked:
        return _completion({"role": "assistant", "content": TRACE}, cost=cost)
    if "Request: step" in asked:
        return _completion({"role": "assistant", "content": STEP}, cost=cost)
    reply = _mapping_reply(body, calls)
    return _completion(reply, cost=cost)


def _ledger(root: Path) -> list[dict]:
    rows = []
    paths = [root] if root.name == "cost.jsonl" else list(root.rglob("cost.jsonl"))
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _job_ledger(folder: Path) -> list[dict]:
    return _ledger(Path(folder) / "cost.jsonl")


def _usd(row: dict) -> float:
    value = row.get("cost_usd")
    if value is None:
        value = row.get("usd")
    return float(value or 0)


def _write_records(root: Path, specs: list[tuple[str, str | None]]) -> list[str]:
    lines = ["record_id"]
    ids = []
    for name, text in specs:
        record = root / "synth" / "records" / name
        record.mkdir(parents=True, exist_ok=True)
        import numpy as np

        np.save(record / "signal.npy", np.zeros((12, 40), dtype=np.float32))
        body = {
            "fs": 500,
            "n_samples": 40,
            "channels": ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
            "dataset": "synth",
            "record_id": name,
            "diagnoses": [{"id": "dx", "label": "N"}],
        }
        (record / "label.json").write_text(json.dumps(body), encoding="utf-8")
        if text is not None:
            (record / "context.txt").write_text(text, encoding="utf-8")
        lines.append(name)
        ids.append(f"dataset:synth/{name}")
    (root / "synth" / "records.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    return ids


def _confirm(tmp_path: Path, signal_ids: list[str], *, reasoning: bool = True):
    base = _foundation()
    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    graph = tmp_path / "graphs"
    if not (graph / "demo.graphml").is_file():
        graph.mkdir(exist_ok=True)
        base._graph(graph)
    names = [item.split("/", 1)[1] for item in signal_ids]
    saved = save_split("synth", names, [])
    return put_setup(
        base._agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator="GroundTruthLudb",
        reasoning=reasoning,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=signal_ids,
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )


def _patch_delineation(monkeypatch: pytest.MonkeyPatch) -> None:
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

    def fill_delineation(**kwargs):
        cache = kwargs["cache"]
        cache.add_beats([
            HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=20), leads={"II": {"R_peaks": 10}}),
        ], 0, 40)

    monkeypatch.setattr("symptom_detection.signal_eval.fill_delineation", fill_delineation)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (object(), name))


def _run(monkeypatch, tmp_path, cells, manifest, handler, *, limit: float):
    from app.evaluation_job import start_job
    from ecgpipeline.paid_attempt import override_transport

    module = _httpx()
    graph = tmp_path / "graphs"
    with override_transport(lambda sync: module.MockTransport(handler)):
        return start_job(
            cells,
            setup_id=manifest["setup_id"],
            delineator="GroundTruthLudb",
            cost_limit_usd=limit,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )


def _calls_before(body: str) -> list[str]:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return []
    found: list[str] = []
    for message in payload.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            name = function.get("name") if isinstance(function, dict) else ""
            if name:
                found.append(str(name))
    return found


def test_cap_never_exceeded_with_parallel_workers(monkeypatch, tmp_path: Path) -> None:
    """AC11: five tests, mapping plus judge, pool width 4, ledger stays at or below $2.50."""
    base = _foundation()
    datasets = tmp_path / "datasets"
    base._isolate(monkeypatch, tmp_path, datasets)
    _patch_delineation(monkeypatch)
    ids = _write_records(datasets, [(f"rec{index}", QUOTE) for index in range(1, 6)])
    manifest = _confirm(tmp_path, ids)
    _install_prices(monkeypatch, "frozen-map", "frozen-reason", "frozen-judge")
    module = _httpx()
    sends = {"n": 0}

    def handler(request):
        sends["n"] += 1
        return module.Response(200, json=_reply(_body(request), _calls_before(_body(request))))

    import mapping.orchestrate as orchestrate
    from app.evaluation_cost import AttemptCostGate, JobBudget, attempt_ceiling_usd

    reserves: list[float] = []
    original_request = AttemptCostGate.on_request

    def on_request(self, info):
        price = self._price_for(str(info.model or ""))
        if price is not None:
            reserves.append(attempt_ceiling_usd(info, price))
        return original_request(self, info)

    monkeypatch.setattr(AttemptCostGate, "on_request", on_request)

    widths: list[int] = []
    ceilings: list[int] = []
    real_pool = orchestrate.mapping_worker_pool
    real_init = JobBudget.__init__

    def pool(cfg, **kwargs):
        built = real_pool(cfg, **kwargs)
        widths.append(built.start_width)
        return built

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        ceilings.append(self.configured_max_concurrency)

    monkeypatch.setattr(orchestrate, "mapping_worker_pool", pool)
    monkeypatch.setattr(JobBudget, "__init__", init)
    cells = [
        {"signal_id": signal_id, "step": step, "force": True}
        for signal_id in ids
        for step in ("mapping", "reasoning", "judge")
    ]
    result = _run(monkeypatch, tmp_path, cells, manifest, handler, limit=2.5)
    by_status = {}
    for row in result["tests"]:
        by_status.setdefault(row["status"], []).append(row["signal_id"])
    assert sorted(by_status) == ["complete", "stopped_cost_cap"], [
        (row["status"], row.get("failure"), (row.get("usage") or {}).get("calls"), (row.get("cells") or {}).get("mapping"), (row.get("cells") or {}).get("judge"))
        for row in result["tests"]
    ]
    assert len(by_status["complete"]) == 2
    assert len(by_status["stopped_cost_cap"]) == 3
    rows = _job_ledger(result["folder"])
    assert rows
    assert all(abs(_usd(row) - 0.30) < 1e-9 for row in rows)
    assert sum(_usd(row) for row in rows) <= 2.5
    assert sends["n"] == len(rows)
    assert reserves and all(abs(amount - 0.50) < 1e-9 for amount in reserves)
    assert widths and widths[0] == 4
    assert 16 in ceilings
    reason_cfg = (Path(__file__).resolve().parents[2] / "data" / "reasoning_agents" / "V8" / "config.yaml").read_text(encoding="utf-8")
    assert "start_width: 4" in reason_cfg


def test_judge_single_admission(monkeypatch, tmp_path: Path) -> None:
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import AttemptCostGate, bind_paid_llm, job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport

    _install_prices(monkeypatch, "frozen-judge")
    module = _httpx()
    seen: list[str] = []
    original = AttemptCostGate.on_request

    def on_request(self, info):
        seen.append(info.attempt_id)
        return original(self, info)

    monkeypatch.setattr(AttemptCostGate, "on_request", on_request)

    def handler(request):
        return module.Response(200, json=_completion({"role": "assistant", "content": STEP}))

    with override_use_case_models({"reasoning_judge": "frozen-judge"}):
        with job_budget(2, run_path=tmp_path, prices={
            "fetched_at": "2026-01-01T00:00:00+00:00",
            "frozen-judge": {
                "p_in": 0.0,
                "p_out": 0.0005,
                "max_completion_tokens": 1000,
                "fetched_at": "2026-01-01T00:00:00+00:00",
            },
        }):
            with override_transport(lambda sync: module.MockTransport(handler)):
                bind_paid_llm(chat_openai("reasoning_judge", max_retries=0)).invoke([HumanMessage(content="Request: step")])
    assert len(seen) == 1


def test_cost_above_reservation_stops_job(monkeypatch, tmp_path: Path) -> None:
    base = _foundation()
    datasets = tmp_path / "datasets"
    base._isolate(monkeypatch, tmp_path, datasets)
    _patch_delineation(monkeypatch)
    ids = _write_records(datasets, [("over", QUOTE)])
    manifest = _confirm(tmp_path, ids)
    _install_prices(monkeypatch, "frozen-map", "frozen-reason", "frozen-judge")
    module = _httpx()

    def handler(request):
        return module.Response(200, json=_reply(_body(request), _calls_before(_body(request)), cost=0.80))

    from app.evaluation_job import show_public_evaluation

    result = _run(
        monkeypatch,
        tmp_path,
        [{"signal_id": ids[0], "step": step, "force": True} for step in ("mapping", "reasoning", "judge")],
        manifest,
        handler,
        limit=0.60,
    )
    shown = show_public_evaluation(result["folder"])
    assert "over cap by $" in str(shown.get("text") or "")
    assert shown["status"] == "stopped_cost_cap"


def test_retries_keep_or_release_the_charge(monkeypatch, tmp_path: Path) -> None:
    """AC12: unusable body twice, then the timeout classes the design names."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import bind_paid_llm, job_budget, load_rows
    from ecgpipeline.llm_recording import read_recording, record_model_io
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    prices = {
        "fetched_at": "2026-01-01T00:00:00+00:00",
        "openai/gpt-test": {
            "p_in": 0.0,
            "p_out": 0.0005,
            "max_completion_tokens": 1000,
            "fetched_at": "2026-01-01T00:00:00+00:00",
        },
    }

    def invoke(folder: Path, transport, *, retries: int = 2):
        from graph_building.cost import RunCostCallback

        with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
            with job_budget(5, run_path=folder, prices=prices):
                with record_model_io(folder / "recording.jsonl"):
                    with override_transport(lambda sync: module.MockTransport(transport)):
                        llm = bind_paid_llm(chat_openai("diagnosis_matching", max_retries=retries))
                        llm.invoke(
                            [HumanMessage(content="hi")],
                            config={"callbacks": [RunCostCallback(folder, "openai/gpt-test")]},
                        )

    state = {"n": 0}

    def unusable(request):
        state["n"] += 1
        if state["n"] <= 2:
            return module.Response(200, content=b"not-json", headers={"content-type": "application/json"})
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.30))

    body = tmp_path / "body"
    invoke(body, unusable, retries=0)
    requests = [line for line in read_recording(body / "recording.jsonl") if line["kind"] == "request"]
    assert len(requests) == 3
    assert len({line["invoke_id"] for line in requests}) == 1
    failed = [row for row in load_rows(body) if row.get("category") == "failed_attempt"]
    assert len(failed) == 2
    # STA-503: a failed attempt with no provider charge is logged at $0, never at a reservation.
    assert all(_usd(row) == 0.0 and row.get("usd_source") == "none" for row in failed)
    loaded = load_rows(body)
    assert any(row.get("category") != "failed_attempt" and abs(_usd(row) - 0.30) < 1e-9 for row in loaded), [
        (row.get("category"), row.get("cost_usd"), row.get("usd")) for row in loaded
    ]

    def once(exc_factory, folder: Path):
        state["n"] = 0

        def transport(request):
            state["n"] += 1
            if state["n"] == 1:
                raise exc_factory("scripted")
            return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.30))

        invoke(folder, transport)
        return load_rows(folder), read_recording(folder / "recording.jsonl")

    for name in ("ReadTimeout", "WriteTimeout", "RemoteProtocolError"):
        rows, lines = once(getattr(module, name), tmp_path / name)
        assert any(row.get("category") == "failed_attempt" for row in rows), name
        assert any(line["kind"] == "error" and line["sent"] is True for line in lines), name

    for name in ("ConnectTimeout", "PoolTimeout"):
        rows, lines = once(getattr(module, name), tmp_path / name)
        assert not any(row.get("category") == "failed_attempt" for row in rows), name
        error = next(line for line in lines if line["kind"] == "error")
        assert error["sent"] is False, name


def test_max_tokens_absent_outside_a_budget(monkeypatch, tmp_path: Path) -> None:
    """AC13: a kb_building call with no budget sends neither token bound."""
    from langchain_core.messages import HumanMessage

    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    captured = {}

    def handler(request):
        captured["body"] = json.loads(_body(request))
        return module.Response(200, json=_completion({"role": "assistant", "content": "built"}, cost=0))

    with override_use_case_models({"kb_building": "openai/gpt-test"}):
        with override_transport(lambda sync: module.MockTransport(handler)):
            chat_openai("kb_building", max_retries=0).invoke([HumanMessage(content="build the section")])
    assert "max_tokens" not in captured["body"]
    assert "max_completion_tokens" not in captured["body"]
    del tmp_path


def test_four_outcomes_one_job(monkeypatch, tmp_path: Path) -> None:
    """AC14: error, cap, cache hit, and rules-only, traced through the public readers."""
    base = _foundation()
    datasets = tmp_path / "datasets"
    base._isolate(monkeypatch, tmp_path, datasets)
    _patch_delineation(monkeypatch)
    ids = _write_records(datasets, [
        ("cached", QUOTE),
        ("error", "ERROR-REC " + QUOTE),
        ("capped", "CAPPED " + QUOTE),
        ("rules", None),
    ])
    manifest = _confirm(tmp_path, ids)
    _install_prices(monkeypatch, "frozen-map", "frozen-reason", "frozen-judge")
    module = _httpx()

    def good(request):
        return module.Response(200, json=_reply(_body(request), _calls_before(_body(request))))

    _run(
        monkeypatch,
        tmp_path,
        [{"signal_id": ids[0], "step": step, "force": True} for step in ("mapping", "reasoning", "judge")],
        manifest,
        good,
        limit=5,
    )
    state = {"n": 0}

    def mixed(request):
        state["n"] += 1
        if state["n"] == 1:
            return module.Response(400, json={"error": {"message": "bad request", "type": "invalid_request_error"}})
        return module.Response(200, json=_reply(_body(request), _calls_before(_body(request))))

    from app.evaluation_job import show_public_evaluation

    order = [ids[3], ids[0], ids[1], ids[2]]
    cells = []
    for signal_id in order:
        if signal_id == ids[3]:
            cells.append({"signal_id": signal_id, "step": "rules"})
            continue
        cells.extend({"signal_id": signal_id, "step": step} for step in ("mapping", "reasoning", "judge"))
    result = _run(monkeypatch, tmp_path, cells, manifest, mixed, limit=0.50)
    by_id = {row["signal_id"]: row for row in result["tests"]}
    assert by_id[ids[1]]["status"] == "incomplete"
    error_attempt = json.loads(Path(by_id[ids[1]]["folder"], "result.json").read_text(encoding="utf-8"))
    mapping_output = (((error_attempt.get("result") or {}).get("stages") or {}).get("mapping") or {}).get("output") or {}
    assert str(mapping_output.get("status") or "") != "complete"
    assert by_id[ids[1]].get("failure") == "worker_failed"
    assert any(
        cell.get("status") == "failed"
        for cell in (by_id[ids[1]].get("cells") or {}).values()
    )
    assert by_id[ids[2]]["status"] == "stopped_cost_cap"
    assert any(cell.get("status") == "stopped" for cell in (by_id[ids[2]].get("cells") or {}).values())
    assert by_id[ids[0]]["status"] == "complete"
    assert int((by_id[ids[0]].get("usage") or {}).get("calls") or 0) == 0
    assert by_id[ids[3]]["status"] == "complete"
    assert int((by_id[ids[3]].get("usage") or {}).get("calls") or 0) == 0
    shown = show_public_evaluation(result["folder"])
    shown_by_id = {row["signal_id"]: row for row in shown["tests"]}
    assert shown_by_id[ids[1]]["status"] == "incomplete"
    assert shown_by_id[ids[2]]["status"] == "stopped_cost_cap"
    stored = json.loads(Path(by_id[ids[2]]["folder"], "result.json").read_text(encoding="utf-8"))
    assert stored["status"] == "stopped_cost_cap"
    evaluation = json.loads((Path(result["folder"]) / "evaluation.json").read_text(encoding="utf-8"))
    assert {row["status"] for row in evaluation["tests"]} == {"incomplete", "stopped_cost_cap", "complete"}


def test_stopped_readers_and_summary(monkeypatch, tmp_path: Path) -> None:
    """AC15 and AC16: two complete, three stopped, one reused at $0.

    The fresh test's reasoning stage makes priced calls, so its usage is known
    and the fresh average is that spend.
    """
    import networkx as nx

    base = _foundation()
    datasets = tmp_path / "datasets"
    base._isolate(monkeypatch, tmp_path, datasets)
    _patch_delineation(monkeypatch)
    graph = tmp_path / "graphs"
    graph.mkdir()
    built = nx.DiGraph()
    built.add_node("age", type="Patient", datatype="number", Name="Age")
    built.add_node("N", type="Diagnosis", Name="Normal")
    nx.write_graphml(built, graph / "demo.graphml")
    features = graph / "ecg_features"
    features.mkdir()
    (features / "age.py").write_text("VALUE = 1\n", encoding="utf-8")
    specs = [
        ("fresh", "SPEND-SIX " + QUOTE),
        ("stop1", "STOP-1 " + QUOTE),
        ("stop2", "STOP-2 " + QUOTE),
        ("stop3", "STOP-3 " + QUOTE),
        ("reused", QUOTE),
    ]
    ids = _write_records(datasets, specs)
    manifest = _confirm(tmp_path, ids)
    _install_prices(monkeypatch, "frozen-map", "frozen-reason", "frozen-judge")
    module = _httpx()

    def good(request):
        body = _body(request)
        if "frozen-reason" in body:
            return module.Response(200, json=_completion(_reasoning_message(body), cost=_REASONING_USD))
        return module.Response(200, json=_reply(body, _calls_before(body)))

    _run(
        monkeypatch,
        tmp_path,
        [{"signal_id": ids[-1], "step": step, "force": True} for step in ("mapping", "reasoning", "judge")],
        manifest,
        good,
        limit=5,
    )
    result = _run(
        monkeypatch,
        tmp_path,
        [{"signal_id": signal_id, "step": step} for signal_id in ids for step in ("mapping", "reasoning", "judge")],
        manifest,
        good,
        limit=2.5,
    )
    totals = result["totals"]
    assert totals["completed"] == 2, [(r["status"], r.get("failure"), (r.get("usage") or {}) ) for r in result["tests"]]
    assert totals["total"] == 5
    assert totals["stopped"] == 3
    assert totals["unknown"] == 0, [
        (row["status"], (row.get("free") or {}).get("verdict")) for row in result["tests"]
    ]
    assert totals["reused_note"] == "1 reused at $0"
    fresh = next(row for row in result["tests"] if row["signal_id"] == ids[0])
    fresh_usage = fresh.get("usage") or {}
    # One fresh test: five mapping/judge calls at $0.30 (read, submit, finish, and
    # two judge calls) and six reasoning calls at $0.02.
    assert fresh_usage.get("usd_known") is True
    assert fresh_usage.get("calls") == 11
    assert fresh_usage.get("usd") == pytest.approx(1.62)
    assert totals["avg_usd_per_fresh_test"] == pytest.approx(1.62)
    reused = next(row for row in result["tests"] if row["signal_id"] == ids[-1])
    assert int((reused.get("usage") or {}).get("calls") or 0) == 0
    stopped = [row for row in result["tests"] if row["status"] == "stopped_cost_cap"]
    assert len(stopped) == 3
    assert all((row.get("reasoning") or {}).get("verdict") == "stopped" for row in stopped)
    assert all((row.get("reasoning") or {}).get("verdict") != "fail" for row in stopped)
    assert totals["reasoning_fail"] == sum(
        1 for row in result["tests"] if (row.get("reasoning") or {}).get("verdict") == "fail"
    )
    from ecgpipeline.paths import GENERATED_ROOT
    from evaluation.arm_agreement import compare_selected_arms

    compared = compare_selected_arms(GENERATED_ROOT / "evaluation_setups", [manifest])
    assert compared["stopped_note"] == "stopped: 3"
    complete = [row for row in result["tests"] if row["status"] == "complete"]
    free_pool = totals["free_diagnosis"]
    recomputed = _pool([row["free"] for row in complete])
    for policy in ("semi_as_match", "semi_as_miss"):
        assert free_pool[policy]["precision"] == recomputed[policy]["precision"]
        assert free_pool[policy]["recall"] == recomputed[policy]["recall"]

    bare = tmp_path / "datasets-na"
    base._isolate(monkeypatch, tmp_path, bare)
    na_ids = _write_records(bare, [("plain", None)])
    na_manifest = _confirm(tmp_path, na_ids, reasoning=False)
    na = _run(
        monkeypatch,
        tmp_path,
        [{"signal_id": na_ids[0], "step": "rules"}],
        na_manifest,
        good,
        limit=2,
    )
    assert na["totals"]["avg_usd_per_fresh_test"] == "n/a"


def _pool(rows: list[dict]) -> dict:
    from evaluation.scoring import SubtypeIndex, diagnosis_pool

    return diagnosis_pool(rows, SubtypeIndex())


def test_rerun_stopped_finishes_without_recalling_the_done_tests(monkeypatch, tmp_path: Path, capsys) -> None:
    """AC17: a forced job stops at 2/5. The CLI rerun finishes 5/5 with 0 calls on those two."""
    base = _foundation()
    datasets = tmp_path / "datasets"
    base._isolate(monkeypatch, tmp_path, datasets)
    _patch_delineation(monkeypatch)
    ids = _write_records(datasets, [(f"rec{index}", QUOTE) for index in range(1, 6)])
    manifest = _confirm(tmp_path, ids)
    _install_prices(monkeypatch, "frozen-map", "frozen-reason", "frozen-judge")
    module = _httpx()

    def handler(request):
        return module.Response(200, json=_reply(_body(request), _calls_before(_body(request))))

    cells = [
        {"signal_id": signal_id, "step": step, "force": True}
        for signal_id in ids
        for step in ("mapping", "reasoning", "judge")
    ]
    first = _run(monkeypatch, tmp_path, cells, manifest, handler, limit=2.5)
    finished = {row["signal_id"] for row in first["tests"] if row["status"] == "complete"}
    assert len(finished) == 2
    assert sum(1 for row in first["tests"] if row["status"] == "stopped_cost_cap") == 3
    from app.config import settings
    from ecgpipeline.cli import build_parser
    from ecgpipeline.paid_attempt import override_transport

    graph = tmp_path / "graphs"
    monkeypatch.setattr(settings, "graph_root", graph)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "signals")
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path / "uploaded")
    args = build_parser().parse_args([
        "evaluate", "run",
        "--kb", "demo.graphml",
        "--cost-limit", "10",
        "--rerun-stopped", str(first["folder"]),
        "--json",
        "--tests", ids[0],
    ])
    with override_transport(lambda sync: module.MockTransport(handler)):
        code = args.func(args)
    assert code == 0
    captured = capsys.readouterr().out
    payload, _end = json.JSONDecoder().raw_decode(captured[captured.find("{") :])
    assert payload["totals"]["completed"] == 5
    assert payload["totals"]["total"] == 5
    for row in payload["tests"]:
        if row["signal_id"] in finished:
            assert int((row.get("usage") or {}).get("calls") or 0) == 0
    request_path = Path(payload["folder"]) / "request.json"
    stored = json.loads(request_path.read_text(encoding="utf-8"))
    assert stored.get("rerun_of")
    assert all(not cell.get("force") for cell in stored.get("cells") or [])


def test_meaning_search_near_the_cap(monkeypatch, tmp_path: Path) -> None:
    """AC18: a separate near-cap job refuses the embedding and reports meaning_refused cost_limit."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import bind_paid_llm, emit_usage, job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models, resolve_embedding_model
    from ecgpipeline.paid_attempt import override_transport
    from graph_building.cost import CostLimitReached

    monkeypatch.setenv("API_KEY", "scripted")
    embed = resolve_embedding_model()
    assert embed
    module = _httpx()
    sends = {"embed": 0}

    def handler(request):
        if "embedding" in str(request.url):
            sends["embed"] += 1
        return module.Response(200, json=_completion({"role": "assistant", "content": "no"}))

    prices = {
        "fetched_at": "2026-01-01T00:00:00+00:00",
        embed: {"p_in": 1.0, "p_out": 0.0, "max_completion_tokens": 1, "fetched_at": "2026-01-01T00:00:00+00:00"},
        "openai/gpt-test": {
            "p_in": 0.0, "p_out": 0.0005, "max_completion_tokens": 1000, "fetched_at": "2026-01-01T00:00:00+00:00",
        },
    }
    case = {"reads": {"documents": {"note": {"name": "note", "text": "The patient has chest pain."}}}}
    with job_budget(2, run_path=tmp_path, prices=prices) as budget:
        emit_usage(model=embed, usd=1.90)
        with override_transport(lambda sync: module.MockTransport(handler)):
            raw = meaning_search(case, "chest", tmp_path / "meaning")
            with pytest.raises(CostLimitReached):
                with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
                    bind_paid_llm(chat_openai("diagnosis_matching", max_retries=0)).invoke(
                        [HumanMessage(content="next")],
                    )
    payload = json.loads(raw)
    assert sends["embed"] == 0
    assert payload["hits"]
    assert payload["hits"][0]["meaning_refused"] == "cost_limit"
    assert budget.stop_reason == "cost_limit"
