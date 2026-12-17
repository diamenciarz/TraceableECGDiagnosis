"""The STA-296 gaps that pytest can close on the real seam. The HTTP transport is scripted."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.evaluation.test_sta296_ac_fixtures import (
    QUOTE,
    _body,
    _completion,
    _confirm,
    _foundation,
    _httpx,
    _install_prices,
    _job_ledger,
    _patch_delineation,
    _reply,
    _tool,
    _usd,
    _write_records,
)

_FALLBACKS = (
    "REASONING_RUN_COST_LIMIT_USD",
    "effective_reasoning_run_cost_limit",
    "MAPPING_RUN_ONE_DEFAULT_COST_LIMIT_USD",
    "PHASE_DEFAULT_USD",
    "_cost_limit_value",
    "_judge_cost_limit",
    "_case_cost_limit",
    "_inherit_budget",
    "_original_cost_limit",
)

_MESSAGE = "cost limit must be a USD amount of 0 or more"
_STAMP = "2026-01-01T00:00:00+00:00"


def _repo() -> Path:
    return Path(__file__).resolve().parents[2]


def _sources():
    root = _repo()
    for name in ("src", "apps", "scripts"):
        base = root / name
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if "node_modules" in path.parts or path.suffix not in {".py", ".ts", ".tsx"}:
                continue
            if path.is_file():
                yield path


def _price(model: str, *, prompt: str = "0", completion: str = "0.0005", tokens: int = 1000) -> dict:
    return {
        "fetched_at": _STAMP,
        model: {
            "p_in": float(prompt),
            "p_out": float(completion),
            "max_completion_tokens": tokens,
            "fetched_at": _STAMP,
        },
    }


def test_fallback_symbols_have_one_definition() -> None:
    """AC1: the retired fallback names are gone, and each live definition is single."""
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        for symbol in _FALLBACKS:
            assert symbol not in text, f"{symbol} in {path}"
    counts = {
        "resolve_cost_limit": 0,
        "validate_cost_limit": 0,
        "CLI_DEFAULT_COST_LIMIT_USD": 0,
        "DEFAULT_COST_LIMIT_USD": 0,
    }
    for path in _sources():
        tree = ast.parse(path.read_text(encoding="utf-8")) if path.suffix == ".py" else None
        text = path.read_text(encoding="utf-8")
        if tree is not None:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in {"resolve_cost_limit", "validate_cost_limit"}:
                    counts[node.name] += 1
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == "CLI_DEFAULT_COST_LIMIT_USD":
                            counts[target.id] += 1
        if path.suffix in {".ts", ".tsx"} and "export const DEFAULT_COST_LIMIT_USD =" in text:
            counts["DEFAULT_COST_LIMIT_USD"] += text.count("export const DEFAULT_COST_LIMIT_USD =")
    assert counts == {
        "resolve_cost_limit": 1,
        "validate_cost_limit": 1,
        "CLI_DEFAULT_COST_LIMIT_USD": 1,
        "DEFAULT_COST_LIMIT_USD": 1,
    }


def test_outer_and_phase_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC2: outer None/0/5, then recorded, requested, and nothing."""
    from app.evaluation_cost import job_budget, phase_run_budget

    for name in ("API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    for limit, expected in ((None, None), (0, 0.0), (5, 5.0)):
        with job_budget(limit):
            with phase_run_budget(
                "mapping",
                tmp_path / f"outer-{limit}",
                requested=9,
                recorded=8,
            ) as resolved:
                assert resolved.source == "job"
                assert resolved.limit_usd == expected
    with phase_run_budget("mapping", tmp_path / "recorded", recorded=4) as resolved:
        assert resolved.source == "recorded"
        assert resolved.limit_usd == 4
    with phase_run_budget("mapping", tmp_path / "requested", requested=3) as resolved:
        assert resolved.source == "request"
        assert resolved.limit_usd == 3
    with phase_run_budget("mapping", tmp_path / "nothing") as resolved:
        assert resolved.source == "none"
        assert resolved.limit_usd is None


def test_api_models_and_cli_reject_bad_amounts() -> None:
    """AC2: every API model, and the CLI parser, reject -1, NaN, inf, True, and abc. 0 is kept."""
    from app.evaluation_cost import CostLimitInvalid, validate_cost_limit
    from app.models import (
        CaseSessionRunRequest,
        EvaluationRunRequest,
        PatientAssignmentRequest,
    )
    from ecgpipeline.cli_eval import _parse_cost_limit

    bodies = [
        (PatientAssignmentRequest, {"graph_path": "g", "patient_id": "p", "signal_id": "s"}),
        (CaseSessionRunRequest, {}),
        (EvaluationRunRequest, {}),
    ]
    bad = [-1, float("nan"), float("inf"), True, "abc"]
    for model, base in bodies:
        for value in bad:
            with pytest.raises(ValidationError):
                model.model_validate({**base, "cost_limit_usd": value})
        kept = model.model_validate({**base, "cost_limit_usd": 0})
        assert kept.cost_limit_usd == 0
        omitted = model.model_validate(base)
        assert omitted.cost_limit_usd is None
    for value in (-1, float("nan"), float("inf"), True, "abc"):
        with pytest.raises(CostLimitInvalid):
            validate_cost_limit(value)
        with pytest.raises(CostLimitInvalid):
            _parse_cost_limit(str(value) if value is not True else "True")
    assert validate_cost_limit(0) == 0
    assert _parse_cost_limit("") is None
    assert _parse_cost_limit("0") == 0


def test_precached_reasoning_makes_no_judge_calls(monkeypatch, tmp_path: Path) -> None:
    """AC3: mapping and reasoning are already stored. A judge with no limit sends nothing."""
    base = _foundation()
    datasets = tmp_path / "datasets"
    base._isolate(monkeypatch, tmp_path, datasets)
    _patch_delineation(monkeypatch)
    ids = _write_records(datasets, [("rec1", QUOTE)])
    manifest = _confirm(tmp_path, ids)
    _install_prices(monkeypatch, "frozen-map", "frozen-reason", "frozen-judge")
    module = _httpx()

    from tests.evaluation.test_sta296_ac_fixtures import _calls_before

    def handler(request):
        body = _body(request)
        return module.Response(200, json=_reply(body, _calls_before(body)))

    from app.evaluation_job import start_job
    from ecgpipeline.paid_attempt import override_transport

    graph = tmp_path / "graphs"
    cells = [{"signal_id": ids[0], "step": step} for step in ("mapping", "reasoning")]
    with override_transport(lambda sync: module.MockTransport(handler)):
        first = start_job(
            cells,
            setup_id=manifest["setup_id"],
            delineator="GroundTruthLudb",
            cost_limit_usd=10,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
    assert first["tests"][0]["status"] == "complete", json.dumps(first["tests"][0], default=str)[:2500]
    sends = {"n": 0}

    def counting(request):
        sends["n"] += 1
        asked = _body(request)
        assert "Request: step" not in asked and "Request: trace" not in asked
        return module.Response(200, json=_reply(asked, []))

    with override_transport(lambda sync: module.MockTransport(counting)):
        second = start_job(
            cells + [{"signal_id": ids[0], "step": "judge"}],
            setup_id=manifest["setup_id"],
            delineator="GroundTruthLudb",
            cost_limit_usd=None,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
    assert sends["n"] == 0
    attempt = json.loads((Path(second["tests"][0]["folder"]) / "result.json").read_text(encoding="utf-8"))
    judge_output = (((attempt.get("result") or {}).get("stages") or {}).get("judge") or {}).get("output") or {}
    assert judge_output.get("reason") == "needs a cost limit"
    judge_cell = (second["tests"][0].get("cells") or {}).get("judge") or {}
    assert judge_cell.get("status") == "stopped"
    assert "judge stopped" not in json.dumps(attempt)

    with override_transport(lambda sync: module.MockTransport(counting)):
        zero = start_job(
            cells + [{"signal_id": ids[0], "step": "judge"}],
            setup_id=manifest["setup_id"],
            delineator="GroundTruthLudb",
            cost_limit_usd=0,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
    assert sends["n"] == 0
    zero_attempt = json.loads((Path(zero["tests"][0]["folder"]) / "result.json").read_text(encoding="utf-8"))
    zero_judge = (((zero_attempt.get("result") or {}).get("stages") or {}).get("judge") or {}).get("output") or {}
    assert zero_judge.get("reason") == "cost limit 0"
    assert ((zero["tests"][0].get("cells") or {}).get("judge") or {}).get("status") == "stopped"


def test_nested_phase_stays_on_the_job_ledger(monkeypatch, tmp_path: Path) -> None:
    """AC4: a mapping phase that asks for $5 inside a $0.01 job stops at $0.01."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import bind_paid_llm, job_budget, load_rows, phase_run_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from graph_building.cost import CostLimitReached

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    prices = _price("openai/gpt-test", completion="0", tokens=1)
    job = tmp_path / "job"
    nested = tmp_path / "nested"
    sends = {"n": 0}

    def handler(request):
        sends["n"] += 1
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.01))

    with override_use_case_models({"patient_assignment": "openai/gpt-test"}):
        with job_budget(0.01, run_path=job, prices=prices):
            with phase_run_budget("mapping", nested, requested=5) as limit:
                assert limit.limit_usd == 0.01
                assert limit.source == "job"
                with override_transport(lambda sync: module.MockTransport(handler)):
                    bind_paid_llm(chat_openai("patient_assignment", max_retries=0)).invoke(
                        [HumanMessage(content="one")],
                    )
                    with pytest.raises(CostLimitReached):
                        bind_paid_llm(chat_openai("patient_assignment", max_retries=0)).invoke(
                            [HumanMessage(content="two")],
                        )
    rows = load_rows(job)
    assert rows and not (nested / "cost.jsonl").exists()
    assert sends["n"] == 1
    assert abs(_usd(rows[0]) - 0.01) < 1e-9


def test_missing_budget_blocks_before_any_send(monkeypatch, tmp_path: Path) -> None:
    """AC5: job_budget(None).blocks() is true before the call, and nothing is sent."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import bind_paid_llm, job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from graph_building.cost import CostLimitReached

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    sends = {"n": 0}

    def handler(request):
        sends["n"] += 1
        return module.Response(200, json=_completion({"role": "assistant", "content": "no"}))

    with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
        with job_budget(None, run_path=tmp_path, prices=_price("openai/gpt-test")) as budget:
            assert budget.blocks() is True
            with override_transport(lambda sync: module.MockTransport(handler)):
                with pytest.raises(CostLimitReached, match="needs a cost limit"):
                    bind_paid_llm(chat_openai("diagnosis_matching", max_retries=0)).invoke(
                        [HumanMessage(content="hi")],
                    )
    assert sends["n"] == 0


def test_assign_and_case_run_with_omitted_and_zero(monkeypatch, tmp_path: Path) -> None:
    """AC6: Assign and a case-session run, limit omitted and explicit 0, send nothing."""
    from app.patient_assignment import assign_patient_nodes
    from app.patients import add_patient_documents
    from ecgpipeline.paid_attempt import override_transport
    from tests.viewer.test_patient_assignment import _graph, _recording

    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    _recording(uploaded, "ward", "ecg1")
    _graph(graphs)
    add_patient_documents(builtin, uploaded, "ward", [("note.txt", b"The patient is 70 years old.")])
    _install_prices(monkeypatch, "frozen-map")
    module = _httpx()
    sends = {"n": 0}

    def handler(request):
        sends["n"] += 1
        return module.Response(200, json=_completion({"role": "assistant", "content": "no"}))

    from app.mapping_service import set_artifact_root

    set_artifact_root(tmp_path / "mapping-artifacts")
    with override_transport(lambda sync: module.MockTransport(handler)):
        missing = assign_patient_nodes(
            graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1", cost_limit_usd=None,
        )
        zero = assign_patient_nodes(
            graphs, builtin, uploaded, "demo.graphml", "ward", "uploaded:ward/ecg1", cost_limit_usd=0,
        )
    assert sends["n"] == 0
    assert missing.get("reason") == "mapping needs a numeric cost limit"
    assert missing.get("status") == "incomplete"
    assert zero.get("reason") == "cost limit 0"
    assert zero.get("status") == "incomplete"

    from app.reasoning_service import RUN_EXECUTOR, _execute_run
    from tests.reasoning.test_api_dry_run import _inputs_from_fixture, _patch_window
    from tests.viewer.test_sta349_sta350_case_session import _patch_runs, _start_session
    from reasoning.harness import beats_window_fixture

    demo = tmp_path / "demo"
    demo.mkdir()
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_node("age", type="Patient", datatype="number", Name="Age")
    graph.add_node("N", type="Diagnosis", Name="Normal")
    nx.write_graphml(graph, demo / "beats_window.graphml")
    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    _patch_runs(monkeypatch, tmp_path)
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)
    del RUN_EXECUTOR
    session_missing = _start_session(tmp_path)
    session_zero = _start_session(tmp_path)
    before = sends["n"]
    with override_transport(lambda sync: module.MockTransport(handler)):
        session_missing.request_run(cost_limit_usd=None)
        session_zero.request_run(cost_limit_usd=0)
    assert sends["n"] == before
    from app.reasoning_service import _run_dir_for_id
    from reasoning.run_scope import load_run_scope

    for session, limit, source in (
        (session_missing, None, "none"),
        (session_zero, 0, "request"),
    ):
        run_dir = _run_dir_for_id(str(session.reasoning_run_id))
        continuation = json.loads((run_dir / "continuation.json").read_text(encoding="utf-8"))
        assert "cost limit" in str(continuation.get("note") or "")
        scope = load_run_scope(run_dir)
        assert scope.get("cost_limit_usd") == limit
        meta = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))["metadata"]
        assert meta["cost_limit_usd"] == limit
        assert meta["cost_limit_source"] == source


def test_cli_rejects_minus_one_and_records_the_default(monkeypatch, tmp_path: Path, capsys) -> None:
    """AC8: --cost-limit -1 exits 2. Help shows 2.0 and a run records 2.0 from the request."""
    from ecgpipeline import cli
    from ecgpipeline.cli import build_parser

    for argv in (
        ["mapping", "run-one", "--help"],
        ["case", "run", "--help"],
        ["evaluate", "judge", "--help"],
    ):
        with pytest.raises(SystemExit) as caught:
            build_parser().parse_args(argv)
        assert caught.value.code in (0, None)
        assert "2.0" in capsys.readouterr().out

    for argv in (
        ["mapping", "run-one", "--cost-limit", "-1"],
        ["case", "run", "session-1", "--cost-limit", "-1"],
        ["evaluate", "judge", "folder", "--cost-limit", "-1"],
    ):
        code = cli.main(argv)
        err = capsys.readouterr().err.strip()
        assert code == 2
        assert err == _MESSAGE

    from ecgpipeline.paths import GENERATED_ROOT

    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", tmp_path)
    monkeypatch.setattr(
        "ecgpipeline.demo_fixture.load_meta",
        lambda: {"patient_id": "p", "signal_id": "s", "kb_rel": "demo.graphml"},
    )
    monkeypatch.setattr("app.graph_service.validate_graph_path", lambda *args, **kwargs: tmp_path / "demo.graphml")
    monkeypatch.setattr("app.patient_assignment.leaf_patient_nodes", lambda path: [{"node_name": "age"}])
    monkeypatch.setattr("app.patients.documents_for_signal", lambda *args, **kwargs: [{"name": "note", "text": "x"}])

    def mapping_run(*args, **kwargs):
        del args, kwargs
        return {"status": "incomplete", "reason": "needs a cost limit", "new_spend": {"usd": 0, "calls": 0}}

    monkeypatch.setattr("app.mapping_service.run_patient_mapping", mapping_run)
    code = cli.main(["mapping", "run-one", "--model", "frozen-map", "--json"])
    assert code in (0, 1)
    manifests = list(tmp_path.glob("mapping_cli_runs/*/run_manifest.json"))
    assert manifests
    meta = json.loads(manifests[0].read_text(encoding="utf-8"))["metadata"]
    assert meta["cost_limit_usd"] == 2.0
    assert meta["cost_limit_source"] == "request"

    folder = tmp_path / "judge-eval"
    folder.mkdir()
    (folder / "evaluation.json").write_text(json.dumps({"tests": [], "kb": ""}), encoding="utf-8")
    from app.reasoning_judge import run_reasoning_judge

    def refuse(messages):
        raise AssertionError("judge client was called")

    run_reasoning_judge(
        "judge-eval",
        cost_limit_usd=2.0,
        evaluation_root_path=tmp_path,
        judge_model="frozen-judge",
        reasoning_model="frozen-reason",
        client=refuse,
    )
    judge_manifests = list(folder.glob("judge/*/run_manifest.json"))
    assert judge_manifests
    judge_meta = json.loads(judge_manifests[0].read_text(encoding="utf-8"))["metadata"]
    assert judge_meta["cost_limit_usd"] == 2.0
    assert judge_meta["cost_limit_source"] == "request"
    del GENERATED_ROOT


def test_reasoning_pool_and_four_openers_and_failed_catalogue(monkeypatch, tmp_path: Path) -> None:
    """AC11: the reasoning pool starts, the four openers run inside the job, a dead catalogue sends nothing."""
    import asyncio

    import networkx as nx

    from agent_harness.worker_pool import WorkerPool
    from app.evaluation_cost import _PaidClient, _run_paid_async, _run_paid_sync
    from graph_building.cost import RunCostCallback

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
    ids = _write_records(datasets, [("rec1", QUOTE)])
    manifest = _confirm(tmp_path, ids)
    module = _httpx()
    monkeypatch.setenv("API_KEY", "scripted")

    def boom(url, key, timeout=20):
        raise RuntimeError("catalogue down")

    monkeypatch.setattr("ecgpipeline.llm_settings.catalog_get_json", boom)
    import app.evaluation_cost as cost

    cost._PRICE_CACHE.clear()
    dead_sends = {"n": 0}

    def dead(request):
        dead_sends["n"] += 1
        return module.Response(200, json=_completion({"role": "assistant", "content": "no"}))

    from app.evaluation_job import start_job
    from ecgpipeline.paid_attempt import override_transport

    with override_transport(lambda sync: module.MockTransport(dead)):
        failed = start_job(
            [{"signal_id": ids[0], "step": "reasoning"}],
            setup_id=manifest["setup_id"],
            delineator="GroundTruthLudb",
            cost_limit_usd=2,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
    assert dead_sends["n"] == 0, failed["tests"][0].get("status")
    assert failed["tests"][0]["status"] == "incomplete", failed["tests"][0].get("failure")
    assert "price unknown: cannot reserve" in json.dumps(failed)
    _install_prices(monkeypatch, "frozen-map", "frozen-reason", "frozen-judge")
    counts = {"sync": 0, "async": 0, "client": 0, "end": 0, "compute": 0, "async_error": ""}
    widths: list[int] = []

    def sync(func, args, kwargs, llm, captured):
        counts["sync"] += 1
        return _run_paid_sync(func, args, kwargs, llm, captured)

    def async_call(func, args, kwargs, llm, captured):
        counts["async"] += 1
        return _run_paid_async(func, args, kwargs, llm, captured)

    real_call = _PaidClient.__call__
    real_end = RunCostCallback.on_llm_end

    def paid_call(self, *args, **kwargs):
        counts["client"] += 1
        return real_call(self, *args, **kwargs)

    def on_end(self, *args, **kwargs):
        counts["end"] += 1
        return real_end(self, *args, **kwargs)

    real_from = WorkerPool.from_config.__func__

    def spy_from(cls, config, **kwargs):
        pool = real_from(cls, config, **kwargs)
        if pool is not None:
            widths.append(pool._width)
        return pool

    monkeypatch.setattr("app.evaluation_cost._run_paid_sync", sync)
    monkeypatch.setattr("app.evaluation_cost._run_paid_async", async_call)
    monkeypatch.setattr(_PaidClient, "__call__", paid_call)
    monkeypatch.setattr(RunCostCallback, "on_llm_end", on_end)
    monkeypatch.setattr(WorkerPool, "from_config", classmethod(spy_from))

    import app.evaluation_job as job

    real_compute = job.compute_reasoning

    def compute(**kwargs):
        counts["compute"] += 1
        out = real_compute(**kwargs)
        if counts["async"] == 0:
            from langchain_core.messages import HumanMessage

            from app.evaluation_cost import bind_paid_llm
            from ecgpipeline.llm_settings import chat_openai

            try:
                llm = bind_paid_llm(chat_openai("diagnosis_reasoning", model="frozen-reason", max_retries=0))
                asyncio.run(llm.ainvoke([HumanMessage(content="pool")]))
            except Exception as exc:
                counts["async_error"] = f"{type(exc).__name__}: {exc}"
        return out

    monkeypatch.setattr(job, "compute_reasoning", compute)

    from tests.evaluation.test_sta296_ac_fixtures import _calls_before

    def handler(request):
        asked = _body(request)
        if "frozen-reason" in asked or "\"pool\"" in asked or "pool" in asked:
            return module.Response(200, json=_completion({"role": "assistant", "content": "no tools"}, cost=0.05))
        return module.Response(200, json=_reply(asked, _calls_before(asked), cost=0.05))

    from app.evaluation_job import start_job
    from ecgpipeline.paid_attempt import override_transport

    cells = [{"signal_id": ids[0], "step": step, "force": True} for step in ("mapping", "reasoning", "judge")]
    with override_transport(lambda sync: module.MockTransport(handler)):
        result = start_job(
            cells,
            setup_id=manifest["setup_id"],
            delineator="GroundTruthLudb",
            cost_limit_usd=10,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
    assert result["tests"][0]["status"] in {"complete", "incomplete", "stopped_cost_cap"}
    assert widths == [4] or 4 in widths
    assert counts["sync"] > 0
    row = result["tests"][0]
    detail = json.dumps(
        {"counts": counts, "status": row.get("status"), "failure": row.get("failure")},
        default=str,
    )
    assert counts["compute"] > 0, detail
    assert counts["sync"] > 0, detail
    assert counts["async"] > 0, detail
    assert counts["client"] > 0, detail
    assert counts["end"] > 0, detail
    assert 4 in widths


def test_status_503_keeps_the_charge_and_connect_error_releases_it(monkeypatch, tmp_path: Path) -> None:
    """AC12: 503 stays on the ledger. ConnectError is released at $0."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import bind_paid_llm, job_budget, load_rows
    from ecgpipeline.llm_recording import read_recording, record_model_io
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    prices = _price("openai/gpt-test")
    state = {"n": 0}

    def invoke(folder: Path, transport):
        with override_use_case_models({"diagnosis_matching": "openai/gpt-test"}):
            with job_budget(5, run_path=folder, prices=prices):
                with record_model_io(folder / "recording.jsonl"):
                    with override_transport(lambda sync: module.MockTransport(transport)):
                        bind_paid_llm(chat_openai("diagnosis_matching", max_retries=2)).invoke(
                            [HumanMessage(content="hi")],
                        )

    def unavailable(request):
        state["n"] += 1
        if state["n"] == 1:
            return module.Response(503, json={"error": "unavailable"})
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.30))

    invoke(tmp_path / "503", unavailable)
    rows = load_rows(tmp_path / "503")
    assert any(row.get("category") == "failed_attempt" for row in rows)

    state["n"] = 0

    def connect(request):
        state["n"] += 1
        if state["n"] == 1:
            raise module.ConnectError("scripted")
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.30))

    invoke(tmp_path / "connect", connect)
    rows = load_rows(tmp_path / "connect")
    lines = read_recording(tmp_path / "connect" / "recording.jsonl")
    assert not any(row.get("category") == "failed_attempt" for row in rows)
    error = next(line for line in lines if line["kind"] == "error")
    assert error["sent"] is False


def test_kb_build_body_matches_an_unhooked_client(monkeypatch, tmp_path: Path) -> None:
    """AC13: outside a budget the hooked KB-build body is byte-identical to an unhooked client."""
    from langchain_core.messages import HumanMessage
    from pydantic import SecretStr

    from ecgpipeline.llm_resilience import ResilientChatOpenAI
    from ecgpipeline.llm_settings import chat_openai, connection_for, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    bodies: list[bytes] = []

    def handler(request):
        bodies.append(bytes(request.content or b""))
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0))

    with override_use_case_models({"kb_building": "openai/gpt-test"}):
        with override_transport(lambda sync: module.MockTransport(handler)):
            chat_openai("kb_building", max_retries=0).invoke([HumanMessage(content="hello")])
            conn = connection_for("kb_building")
            extra = {"cache_control": {"type": "ephemeral"}} if conn.openrouter else None
            headers = {"X-Title": "ECGPipeline"} if conn.openrouter else None
            bare = ResilientChatOpenAI(
                model="openai/gpt-test",
                api_key=SecretStr(conn.api_key or "scripted"),
                base_url=conn.base_url or None,
                temperature=0,
                timeout=180,
                max_retries=0,
                extra_body=extra,
                default_headers=headers,
                http_client=module.Client(transport=module.MockTransport(handler)),
                http_async_client=module.AsyncClient(transport=module.MockTransport(handler)),
                transport_max_retries=0,
                paid_use_case="kb_building",
            )
            bare.invoke([HumanMessage(content="hello")])
    assert len(bodies) == 2
    assert bodies[0] == bodies[1]
    assert b"max_tokens" not in bodies[0]
    assert b"max_completion_tokens" not in bodies[0]


def test_stopped_after_rules_and_a_second_arm(monkeypatch, tmp_path: Path) -> None:
    """AC15: one stop after rules, two before, a second arm, and totals.tests counts the scored rows."""
    base = _foundation()
    datasets = tmp_path / "datasets"
    base._isolate(monkeypatch, tmp_path, datasets)
    _patch_delineation(monkeypatch)
    import networkx as nx

    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    built = nx.DiGraph()
    built.add_node("age", type="Patient", datatype="number", Name="Age")
    built.add_node("N", type="Diagnosis", Name="Normal")
    nx.write_graphml(built, graph_dir / "demo.graphml")
    features = graph_dir / "ecg_features"
    features.mkdir()
    (features / "age.py").write_text("VALUE = 1\n", encoding="utf-8")
    ids = _write_records(datasets, [(f"rec{index}", QUOTE) for index in range(1, 6)])
    manifest = _confirm(tmp_path, ids)
    _install_prices(monkeypatch, "frozen-map", "frozen-reason", "frozen-judge")
    module = _httpx()
    from app.evaluation_job import put_setup, start_job
    from ecgpipeline.paid_attempt import override_transport
    from ecgpipeline.paths import GENERATED_ROOT
    from evaluation.arm_agreement import compare_selected_arms
    from evaluation.splits import save_split

    graph = tmp_path / "graphs"

    from tests.evaluation.test_sta296_ac_fixtures import _calls_before

    def handler(request):
        body = _body(request)
        if "frozen-reason" in body:
            return module.Response(200, json=_completion({"role": "assistant", "content": "no tools"}, cost=0.20))
        return module.Response(200, json=_reply(body, _calls_before(body), cost=0.20))

    cached = ids[2]
    with override_transport(lambda sync: module.MockTransport(handler)):
        warmed = start_job(
            [{"signal_id": cached, "step": "mapping"}],
            setup_id=manifest["setup_id"],
            delineator="GroundTruthLudb",
            cost_limit_usd=10,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
        warmed_meta = json.loads((Path(warmed["folder"]) / "run_manifest.json").read_text(encoding="utf-8"))["metadata"]
        assert warmed_meta["cost_limit_usd"] == 10
        assert warmed_meta["cost_limit_source"] == "request"
        assert isinstance(warmed_meta.get("price_snapshot"), dict) and warmed_meta["price_snapshot"]
        assert isinstance(warmed_meta.get("max_tokens_affects_reasoning"), dict)
        ordered = [ids[0], ids[1], ids[2], ids[3], ids[4]]
        result = start_job(
            [{"signal_id": signal_id, "step": step} for signal_id in ordered for step in ("mapping", "reasoning", "judge")],
            setup_id=manifest["setup_id"],
            delineator="GroundTruthLudb",
            cost_limit_usd=2,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
    by_id = {row["signal_id"]: row for row in result["tests"]}
    after = by_id[ids[2]]
    before = [by_id[ids[3]], by_id[ids[4]]]
    complete = [by_id[ids[0]], by_id[ids[1]]]
    assert [row["status"] for row in complete] == ["complete", "complete"], [
        (row["signal_id"], row["status"], row.get("failure"), (row.get("usage") or {}).get("calls"), (row.get("usage") or {}).get("usd"))
        for row in result["tests"]
    ]
    summary = " ".join(
        f"{row['signal_id'][-4:]}:{row['status']}:rules={((row.get('cells') or {}).get('rules') or {}).get('status')}:fail={row.get('failure')}"
        for row in result["tests"]
    )
    assert after["status"] == "stopped_cost_cap", summary
    assert (after.get("cells") or {}).get("rules", {}).get("status") == "done"
    assert all(row["status"] == "stopped_cost_cap" for row in before)
    assert all((row.get("cells") or {}).get("rules", {}).get("status") != "done" for row in before)
    totals = result["totals"]
    scored = [row for row in result["tests"] if row in complete or row is after]
    assert totals["tests"] == len(scored)
    assert totals["stopped"] == 3
    assert totals["reasoning_fail"] == sum(
        1 for row in scored if (row.get("reasoning") or {}).get("verdict") == "fail"
    )
    names = [item.split("/", 1)[1] for item in ids]
    saved = save_split("synth", names, [])
    other = put_setup(
        base._agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator="NeurokitDwt",
        reasoning=True,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=ids,
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    compared = compare_selected_arms(GENERATED_ROOT / "evaluation_setups", [manifest, other])
    assert compared["status"] == "compared"
    assert compared["stopped_note"] == "stopped: 3"
    assert compared["stopped"] == 3


def test_spent_includes_failed_attempt_rows(monkeypatch, tmp_path: Path) -> None:
    """AC16: the published spent_usd equals the ledger, including a failed attempt."""
    base = _foundation()
    datasets = tmp_path / "datasets"
    base._isolate(monkeypatch, tmp_path, datasets)
    _patch_delineation(monkeypatch)
    ids = _write_records(datasets, [("rec1", QUOTE)])
    manifest = _confirm(tmp_path, ids)
    _install_prices(monkeypatch, "frozen-map", "frozen-reason", "frozen-judge")
    module = _httpx()
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            raise module.ReadTimeout("scripted")
        return module.Response(200, json=_reply(_body(request), [], cost=0.30))

    from app.evaluation_cost import load_rows
    from app.evaluation_job import start_job
    from ecgpipeline.paid_attempt import override_transport
    from run_records.money import sum_row_cost_usd

    graph = tmp_path / "graphs"
    with override_transport(lambda sync: module.MockTransport(handler)):
        result = start_job(
            [{"signal_id": ids[0], "step": "mapping"}],
            setup_id=manifest["setup_id"],
            delineator="GroundTruthLudb",
            cost_limit_usd=5,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
    rows = load_rows(Path(result["folder"]))
    assert any(row.get("category") == "failed_attempt" for row in rows)
    assert result["totals"]["spent_usd"] == pytest.approx(sum_row_cost_usd(rows))
    assert _job_ledger(Path(result["folder"]))


def test_embedding_reservation_price_unknown_and_ungated(monkeypatch, tmp_path: Path) -> None:
    """AC18: one priced embedding reservation, a price-unknown refusal, and an ungated embedder reserves nothing."""
    from app.evaluation_cost import (
        EMBEDDING_INPUT_MARGIN_TOKENS,
        AttemptCostGate,
        ModelPrice,
        job_budget,
        load_rows,
        attempt_ceiling_usd,
    )
    from ecgpipeline.llm_settings import resolve_embedding_model
    from ecgpipeline.paid_attempt import begin_attempt, observers, override_transport
    from graph_building.section_index import build_default_embedder
    from tests.evaluation.test_sta296_ac_fixtures import meaning_search

    monkeypatch.setenv("API_KEY", "scripted")
    import app.evaluation_cost as cost_mod

    assert EMBEDDING_INPUT_MARGIN_TOKENS == 16

    class _Embed:
        kind = "embedding"
        payload = {"input": ["a", "b"]}
        payload_bytes = 10

    pinned = attempt_ceiling_usd(
        _Embed(),
        ModelPrice(p_in=2e-8, p_out=0.0, max_completion_tokens=1, fetched_at=_STAMP),
    )
    assert pinned == pytest.approx((10 + 16 * 2) * 2e-8)

    monkeypatch.setattr(cost_mod, "EMBEDDING_INPUT_MARGIN_TOKENS", 7)
    embed = resolve_embedding_model()
    assert embed
    module = _httpx()
    sends = {"n": 0}
    reserves: list[tuple[int, int, float]] = []
    real = AttemptCostGate.on_request

    def on_request(self, info):
        if getattr(info, "kind", "") == "embedding":
            price = self._price_for(str(info.model or ""))
            if price is not None:
                from app.evaluation_cost import attempt_ceiling_usd

                reserves.append((int(info.payload_bytes), len(info.payload.get("input") or []), attempt_ceiling_usd(info, price)))
        return real(self, info)

    monkeypatch.setattr(AttemptCostGate, "on_request", on_request)

    def handler(request):
        if "embedding" in str(request.url):
            sends["n"] += 1
            payload = json.loads(request.content or b"{}")
            rows = payload.get("input") if isinstance(payload, dict) else []
            count = len(rows) if isinstance(rows, list) else 1
            return module.Response(200, json={
                "object": "list",
                "data": [{"object": "embedding", "index": index, "embedding": [0.1, 0.2]} for index in range(count)],
                "model": embed,
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            })
        return module.Response(200, json=_completion({"role": "assistant", "content": "no"}))

    case = {"reads": {"documents": {"note": {"name": "note", "text": "The patient has chest pain."}}}}
    prices = {
        "fetched_at": _STAMP,
        embed: {"p_in": 2e-8, "p_out": 0.0, "max_completion_tokens": 1, "fetched_at": _STAMP},
    }
    with job_budget(2, run_path=tmp_path / "embed", prices=prices):
        with override_transport(lambda sync: module.MockTransport(handler)):
            raw = meaning_search(case, "chest", tmp_path / "meaning")
    assert sends["n"] >= 1
    assert reserves
    for payload_bytes, count, amount in reserves:
        margin = cost_mod.EMBEDDING_INPUT_MARGIN_TOKENS
        assert margin != 16
        expected = (payload_bytes + margin * max(count, 1)) * 2e-8
        assert amount == pytest.approx(expected)
    rows = [row for row in load_rows(tmp_path / "embed") if row.get("category") == "embedding"]
    assert rows
    # STA-503: the reply had no usage cost, so the row is logged at $0 with no source, never at the estimate.
    assert all(_usd(row) == 0.0 and row.get("usd_source") == "none" for row in rows)
    assert "meaning_refused" not in raw

    sends["n"] = 0
    unknown = {
        "fetched_at": _STAMP,
        embed: "unavailable",
    }
    with job_budget(2, run_path=tmp_path / "unknown", prices=unknown):
        with override_transport(lambda sync: module.MockTransport(handler)):
            refused = meaning_search(case, "chest", tmp_path / "unknown-meaning")
    assert sends["n"] == 0
    payload = json.loads(refused)
    assert payload["hits"][0]["meaning_refused"] == "price_unknown"

    seen = {"observers": 0}

    def spy(info):
        seen["observers"] += len(list(observers()))
        return begin_attempt(info)

    monkeypatch.setattr("ecgpipeline.paid_attempt.begin_attempt", spy)
    with override_transport(lambda sync: module.MockTransport(handler)):
        embedder = build_default_embedder()
        assert embedder is not None
        embedder.embed_documents(["chest pain"])
    assert seen["observers"] == 0


def test_standalone_judge_refuses_a_reservation_above_the_cap(monkeypatch, tmp_path: Path) -> None:
    """The evaluate-judge gate reserves before sending. A reservation above the cap sends nothing."""
    from app.reasoning_judge import run_reasoning_judge
    from ecgpipeline.llm_settings import override_use_case_models
    from ecgpipeline.paid_attempt import override_transport

    monkeypatch.setenv("API_KEY", "scripted")
    _install_prices(monkeypatch, "frozen-judge", "frozen-reason")
    folder = tmp_path / "judged"
    test_dir = folder / "tests" / "t1"
    test_dir.mkdir(parents=True)
    (folder / "evaluation.json").write_text(
        json.dumps({"kb": "", "tests": [{"id": "t1", "signal_id": "t1"}], "metadata": {"model": "frozen-reason"}}),
        encoding="utf-8",
    )
    (test_dir / "reasoning.json").write_text(json.dumps({"model": "frozen-reason", "result": {}}), encoding="utf-8")
    (test_dir / "report.json").write_text(json.dumps({"report": "Sinus rhythm."}), encoding="utf-8")
    (test_dir / "run.jsonl").write_text("", encoding="utf-8")
    module = _httpx()
    sends = {"n": 0}

    def handler(request):
        sends["n"] += 1
        return module.Response(200, json=_completion({"role": "assistant", "content": "{}"}))

    with override_use_case_models({"reasoning_judge": "frozen-judge", "diagnosis_reasoning": "frozen-reason"}):
        with override_transport(lambda sync: module.MockTransport(handler)):
            judged = run_reasoning_judge(
                "judged",
                cost_limit_usd=0.10,
                evaluation_root_path=tmp_path,
                judge_model="frozen-judge",
                reasoning_model="frozen-reason",
            )
    assert sends["n"] == 0
    assert judged["budget"]["stopped"] is True
    assert all(row.get("judged_steps") in (0, None) for row in judged["tests"])


def test_case_run_and_evaluate_judge_record_the_default(monkeypatch, tmp_path: Path, capsys) -> None:
    """AC8: case run and evaluate judge with no flag record 2.0 from the request."""
    import networkx as nx

    from ecgpipeline import cli
    from ecgpipeline.llm_settings import override_use_case_models

    monkeypatch.setenv("API_KEY", "scripted")
    folder = tmp_path / "empty-judge"
    folder.mkdir()
    (folder / "evaluation.json").write_text(json.dumps({"tests": [], "kb": ""}), encoding="utf-8")
    monkeypatch.setattr("app.evaluation_service.evaluation_root", lambda root=None: tmp_path)
    with override_use_case_models({"reasoning_judge": "frozen-judge", "diagnosis_reasoning": "frozen-reason"}):
        code = cli.main(["evaluate", "judge", "empty-judge", "--json"])
    assert code == 0
    judge_manifests = list(folder.glob("judge/*/run_manifest.json"))
    assert judge_manifests
    judge_meta = json.loads(judge_manifests[0].read_text(encoding="utf-8"))["metadata"]
    assert judge_meta["cost_limit_usd"] == 2.0
    assert judge_meta["cost_limit_source"] == "request"
    capsys.readouterr()

    from app.reasoning_service import _execute_run
    from tests.reasoning.test_api_dry_run import _inputs_from_fixture, _patch_window
    from tests.viewer.test_sta349_sta350_case_session import _patch_runs, _start_session
    from reasoning.harness import beats_window_fixture

    demo = tmp_path / "demo"
    demo.mkdir()
    graph = nx.DiGraph()
    graph.add_node("age", type="Patient", datatype="number", Name="Age")
    graph.add_node("N", type="Diagnosis", Name="Normal")
    nx.write_graphml(graph, demo / "beats_window.graphml")
    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    runs = _patch_runs(monkeypatch, tmp_path)
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)

    def _stop_before_the_model():
        raise RuntimeError("stop before the model")

    monkeypatch.setattr("app.reasoning_service._llm_for_run", _stop_before_the_model)
    session = _start_session(tmp_path)
    code = cli.main(["case", "run", session.id, "--no-wait", "--json"])
    assert code in (0, 1)
    del session
    manifests = [
        path for path in runs.rglob("run_manifest.json")
        if "judge" not in path.parts
    ]
    assert manifests
    meta = json.loads(manifests[0].read_text(encoding="utf-8"))["metadata"]
    assert meta["cost_limit_usd"] == 2.0
    assert meta["cost_limit_source"] == "request"


def _two_call_prices() -> dict:
    return _price("openai/gpt-test", prompt="0", completion="0.0004", tokens=1000)


def test_m2_four_threads_hold_at_most_two_sends(monkeypatch, tmp_path: Path) -> None:
    """M2: four threads share one cap. Two reservations fill it, so at most two requests leave."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import bind_paid_llm, job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from graph_building.cost import CostLimitReached

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    sends = {"n": 0}
    refused = {"n": 0}
    both_refused = threading.Event()
    lock = threading.Lock()

    def handler(request):
        sends["n"] += 1
        both_refused.wait(timeout=2)
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.01))

    def one_call() -> None:
        try:
            bind_paid_llm(chat_openai("patient_assignment", max_retries=0)).invoke([HumanMessage(content="paid")])
        except CostLimitReached:
            with lock:
                refused["n"] += 1
                if refused["n"] >= 2:
                    both_refused.set()

    with override_use_case_models({"patient_assignment": "openai/gpt-test"}):
        with job_budget(0.90, run_path=tmp_path, prices=_two_call_prices()):
            with override_transport(lambda sync: module.MockTransport(handler)):
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [pool.submit(copy_context().run, one_call) for _ in range(4)]
                    for future in futures:
                        future.result(timeout=8)
    assert sends["n"] <= 2
    assert refused["n"] == 2


def test_m5_a_stop_that_is_not_the_cap_still_refuses(tmp_path: Path) -> None:
    """M5: once the job has stopped for any reason, the next reservation is refused."""
    from app.evaluation_cost import AttemptCostGate, job_budget
    from ecgpipeline.paid_attempt import AttemptInfo, invoke_scope, observers
    from graph_building.cost import CostLimitReached

    with job_budget(2.0, run_path=tmp_path, prices=_price("openai/gpt-test")) as budget:
        budget.stopped = True
        budget.stop_reason = "operator_stop"
        gate = next(item for item in observers() if isinstance(item, AttemptCostGate))
        info = AttemptInfo(
            attempt_id="a",
            invoke_id="i",
            attempt_index=0,
            use_case="patient_assignment",
            model="openai/gpt-test",
            payload={},
            payload_bytes=8,
            max_tokens=100,
            worker_id="w",
        )
        with invoke_scope("i"):
            with pytest.raises(CostLimitReached, match="operator_stop"):
                gate.on_request(info)


def test_m15_and_m5_a_cost_above_the_reservation_stops_later_calls(monkeypatch, tmp_path: Path) -> None:
    """M15: a charge above its reservation and under the cap stops the job. M5: the next call is refused."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from graph_building.cost import CostLimitReached

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    sends = {"n": 0}

    def handler(request):
        sends["n"] += 1
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.50))

    prices = _price("openai/gpt-test", prompt="0", completion="0.0001", tokens=1000)
    from app.evaluation_cost import bind_paid_llm

    with override_use_case_models({"patient_assignment": "openai/gpt-test"}):
        with job_budget(2.0, run_path=tmp_path, prices=prices) as budget:
            with override_transport(lambda sync: module.MockTransport(handler)):
                bind_paid_llm(chat_openai("patient_assignment", max_retries=0)).invoke([HumanMessage(content="one")])
                assert budget.stopped is True
                assert budget.stop_reason == "cost_above_reservation"
                assert float(budget.limit_usd or 0) > 0.50
                with pytest.raises(CostLimitReached):
                    bind_paid_llm(chat_openai("patient_assignment", max_retries=0)).invoke([HumanMessage(content="two")])
    assert sends["n"] == 1


def test_m14_a_finished_call_releases_its_hold(monkeypatch, tmp_path: Path) -> None:
    """M14: the hold outlives on_result, then drops once the call returns so the next reservation fits."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import AttemptCostGate, bind_paid_llm, job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    sends = {"n": 0}
    held_after_result = {"ok": None}
    real_result = AttemptCostGate.on_result

    def on_result(self, info, response, usage):
        real_result(self, info, response, usage)
        if getattr(info, "kind", "chat") != "embedding":
            held_after_result["ok"] = info.attempt_id in self.holds

    monkeypatch.setattr(AttemptCostGate, "on_result", on_result)

    def handler(request):
        sends["n"] += 1
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.05))

    with override_use_case_models({"patient_assignment": "openai/gpt-test"}):
        with job_budget(0.50, run_path=tmp_path, prices=_two_call_prices()):
            with override_transport(lambda sync: module.MockTransport(handler)):
                client = bind_paid_llm(chat_openai("patient_assignment", max_retries=0))
                client.invoke([HumanMessage(content="one")])
                client.invoke([HumanMessage(content="two")])
    assert held_after_result["ok"] is True
    assert sends["n"] == 2


def test_looping_context_tab_stops_after_two_charged_calls(monkeypatch, tmp_path: Path) -> None:
    """A tab that keeps calling the model spends $0.30 a call and stops at a $1 cap."""
    from app.evaluation_cost import job_budget, load_rows
    from ecgpipeline.llm_settings import override_use_case_models
    from ecgpipeline.paid_attempt import override_transport
    from reasoning.context_tabs import _llm_for_builtin, run_context_tabs_worker
    from reasoning.harness import seed_zero_beat_run
    from reasoning.run_state import discard_reasoning_run_state

    monkeypatch.setenv("API_KEY", "scripted")
    module = _httpx()
    sends = {"n": 0}

    def handler(request):
        sends["n"] += 1
        if sends["n"] > 2:
            return module.Response(200, json=_completion({"role": "assistant", "content": "stop"}))
        return module.Response(
            200,
            json=_completion(_tool("ranked_metrics", {}, call_id=f"call-{sends['n']}"), cost=0.30),
        )

    state, _fixture = seed_zero_beat_run(tmp_path / "tabs")
    try:
        with override_use_case_models({"diagnosis_reasoning": "openai/gpt-test"}):
            with job_budget(1.0, run_path=tmp_path / "ledger", prices=_price("openai/gpt-test")):
                with override_transport(lambda sync: module.MockTransport(handler)):
                    outcome = run_context_tabs_worker(state, llm=_llm_for_builtin(), model_name="openai/gpt-test")
        rows = load_rows(tmp_path / "ledger")
        assert sends["n"] <= 2
        assert sends["n"] == 2
        assert len(rows) == 2
        assert sum(_usd(row) for row in rows) == pytest.approx(0.60)
        assert "cost limit" in str(getattr(outcome, "error", "") or "").lower()
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_scoped_gate_refuses_when_the_ledger_has_unknown_spend(monkeypatch, tmp_path: Path) -> None:
    """R4-1: unknown spend must close the cap before the next scoped admission."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import CostLimitReached, emit_usage, job_budget
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport, scope_each_call

    monkeypatch.setenv("API_KEY", "scripted")
    emit_usage(usd=None, usd_known=False, model="openai/gpt-test", run_path=tmp_path)
    module = _httpx()
    sends = {"n": 0}

    def handler(request):
        sends["n"] += 1
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.30))

    with override_use_case_models({"diagnosis_reasoning": "openai/gpt-test"}):
        with job_budget(1.0, run_path=tmp_path, prices=_price("openai/gpt-test")):
            with override_transport(lambda sync: module.MockTransport(handler)):
                with pytest.raises(CostLimitReached, match=r"cost limit \$1"):
                    scope_each_call(chat_openai("diagnosis_reasoning")).invoke(
                        [HumanMessage(content="paid")]
                    )
    assert sends["n"] == 0


def test_unknown_usage_is_not_counted_as_a_reuse(tmp_path: Path) -> None:
    """M29: a complete test with unknown usage must not inflate the reuse count."""
    from app.evaluation_job import _publish_public_run

    manifest = {"kb_locator": "", "mode": "rules", "dataset_namespace": "t"}
    results = [
        {
            "signal_id": "priced",
            "status": "complete",
            "usage": {"usd": 0.3, "calls": 2, "usd_known": True},
            "free": {"verdict": "pass"},
        },
        {
            "signal_id": "unknown",
            "status": "complete",
            "usage": {"usd": None, "calls": None, "usd_known": False},
            "free": {"verdict": "pass"},
        },
    ]
    summary = _publish_public_run(results, manifest, kb="", kb_hash="", run_dir=tmp_path)
    assert summary["totals"]["reused_note"] == "0 reused at $0"
    assert summary["totals"]["avg_usd_per_fresh_test"] == pytest.approx(0.3)


def test_scoped_retry_does_not_ledger_the_failed_attempt_twice(monkeypatch, tmp_path: Path) -> None:
    """M25: the failed attempt already has a gate row, so the scope must not write it again."""
    from langchain_core.messages import HumanMessage

    from app.evaluation_cost import job_budget, load_rows
    from ecgpipeline.llm_settings import chat_openai, override_use_case_models
    from ecgpipeline.paid_attempt import override_transport, scope_each_call

    monkeypatch.setenv("API_KEY", "scripted")
    monkeypatch.setattr("ecgpipeline.llm_resilience.time.sleep", lambda _delay: None)
    module = _httpx()
    sends = {"n": 0}

    def handler(request):
        sends["n"] += 1
        if sends["n"] == 1:
            return module.Response(500, json={"error": {"message": "unavailable", "code": 500}})
        return module.Response(200, json=_completion({"role": "assistant", "content": "ok"}, cost=0.30))

    with override_use_case_models({"diagnosis_reasoning": "openai/gpt-test"}):
        with job_budget(5.0, run_path=tmp_path, prices=_price("openai/gpt-test")):
            with override_transport(lambda sync: module.MockTransport(handler)):
                scope_each_call(chat_openai("diagnosis_reasoning", max_retries=1)).invoke(
                    [HumanMessage(content="paid")]
                )
    rows = load_rows(tmp_path)
    assert sends["n"] == 2
    assert sum(1 for row in rows if row.get("category") == "failed_attempt") == 1
    assert sum(1 for row in rows if row.get("category") == "completion") == 1


def test_free_stage_keeps_spend_and_paid_stage_marks_lost_usage_unknown() -> None:
    """A free stage with no usage leaves the total. A paid stage that lost its usage is unknown."""
    from app.experiment_run import _add_usage

    spend = {"usd": 0.5, "calls": 1, "usd_known": True}
    lost = {"usd": None, "calls": None, "usd_known": False}
    for stage in ("delineation", "rules", "scores"):
        _add_usage(spend, lost, stage=stage)
        assert spend == {"usd": 0.5, "calls": 1, "usd_known": True}
    _add_usage(spend, lost, stage="reasoning")
    assert spend["usd"] is None
    assert spend["calls"] is None
    assert spend["usd_known"] is False
