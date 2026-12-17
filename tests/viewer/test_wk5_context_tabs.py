"""STA-198 / WK5: background context tabs, kinds, cache, index. No LLM."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from app.case_session import CaseSession, clear_case_sessions, events_since, start_case_session
from app.context_tabs_cache import clear_memory, lookup_tabs, store_tabs
from reasoning.context_tabs import (
    SIGNAL_CONTEXT_PAGE_TYPE,
    UNAVAILABLE_TAB_TEXT,
    build_context_tab_page,
)
from reasoning.wiki_index import build_wiki_index
from reasoning.wiki_pages import build_page, clear_wiki_page_cache


def _meta(_session: CaseSession) -> dict:
    return {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]}


def _evaluate_with(dx: str):
    def evaluate_fn(_session: CaseSession) -> dict:
        return {"candidates": [{"id": dx, "math_status": "present"}]}

    return evaluate_fn


def _records(value: float = 1.0) -> dict:
    return {
        "labs": [
            {
                "metric": "metric_a",
                "value": value,
                "unit": "u",
                "date": "2020-01-01",
                "quote": "q",
                "span": {"doc_id": "d.txt", "start": 0, "end": 1},
            }
        ],
        "meds": [],
        "visits": [],
    }


def _start(tmp_path: Path, **kwargs) -> CaseSession:
    defaults = dict(
        patient_id="p1",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        evaluate_fn=_evaluate_with("DxA"),
        assign_fn=lambda _s: {"assignments": []},
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 200}]),
        patient_records=_records(),
        context_cache_root=tmp_path / "ctx-cache",
        graph=nx.DiGraph(),
        synchronous=True,
    )
    defaults.update(kwargs)
    return start_case_session(**defaults)


@pytest.fixture(autouse=True)
def _reset_sessions():
    clear_case_sessions()
    clear_memory()
    yield
    clear_case_sessions()
    clear_memory()
    clear_wiki_page_cache()


def test_tabs_appear_one_by_one_before_second_is_submitted(tmp_path: Path):
    first_ready = threading.Event()
    release_second = threading.Event()

    def context_tabs_fn(session: CaseSession, request: dict):
        if request["kind"] != "patient_context":
            return {}
        request["on_tab"]({"id": "tab_one", "title": "One", "blocks": []})
        first_ready.set()
        assert release_second.wait(timeout=2)
        request["on_tab"]({"id": "tab_two", "title": "Two", "blocks": []})
        return {}

    session = _start(tmp_path, context_tabs_fn=context_tabs_fn, synchronous=False)
    assert first_ready.wait(timeout=2)
    graph = nx.DiGraph()
    rows = build_wiki_index(graph, stages=session.stages, context_tabs=session.context_tabs)
    ids = {row["id"] for row in rows if row["type"] == "patient_context"}
    assert "tab_one" in ids
    assert "tab_two" not in ids
    page = build_context_tab_page("tab_one", tabs=session.context_tabs)
    assert page["id"] == "tab_one"
    release_second.set()
    assert session._context_done.wait(timeout=2)
    later = build_wiki_index(graph, stages=session.stages, context_tabs=session.context_tabs)
    later_ids = {row["id"] for row in later if row["type"] == "patient_context"}
    assert "tab_two" in later_ids


def test_kinds_index_scopes_and_patient_call_omits_signal(tmp_path: Path):
    seen: list[dict] = []

    def context_tabs_fn(_session: CaseSession, request: dict):
        payload = dict(request)
        payload.pop("on_tab", None)
        payload.pop("graph", None)
        seen.append(payload)
        kind = str(request["kind"])
        request["on_tab"]({"id": kind, "title": kind, "blocks": []})
        return {}

    session = _start(tmp_path, context_tabs_fn=context_tabs_fn)
    kinds = [row["kind"] for row in seen]
    assert kinds == ["patient_context", "signal_context"]
    patient_req = seen[0]
    assert "candidates" not in patient_req
    assert "mapped_context" not in patient_req
    assert "signal_id" not in patient_req
    signal_req = seen[1]
    assert "candidates" in signal_req
    assert "mapped_context" in signal_req
    rows = build_wiki_index(nx.DiGraph(), stages=session.stages, context_tabs=session.context_tabs)
    by_key = {(row["type"], row["id"]): row for row in rows}
    assert by_key[("patient_context", "patient_context")]["status"] == "ready"
    assert by_key[("signal_context", "signal_context")]["status"] == "ready"


def test_cache_reuses_patient_tabs_rebuilds_signal_and_survives_reload(tmp_path: Path):
    calls: list[tuple[str, str]] = []

    def context_tabs_fn(session: CaseSession, request: dict):
        calls.append((session.signal_id, str(request["kind"])))
        request["on_tab"](
            {
                "id": f"{request['kind']}_{session.signal_id.split('/')[-1]}",
                "title": request["kind"],
                "blocks": [{"id": "b", "kind": "text", "text": "ok"}],
            }
        )
        return {}

    cache_root = tmp_path / "ctx-cache"
    first = _start(
        tmp_path,
        signal_id="uploaded:demo/one",
        context_tabs_fn=context_tabs_fn,
        evaluate_fn=_evaluate_with("DxA"),
        context_cache_root=cache_root,
    )
    assert ("uploaded:demo/one", "patient_context") in calls
    assert ("uploaded:demo/one", "signal_context") in calls
    patient_ids = [tab["id"] for tab in first.context_tabs if tab.get("scope") == "patient_context"]

    second = _start(
        tmp_path,
        signal_id="uploaded:demo/two",
        context_tabs_fn=context_tabs_fn,
        evaluate_fn=_evaluate_with("DxB"),
        context_cache_root=cache_root,
        patient_records=_records(),
    )
    patient_calls = [item for item in calls if item[1] == "patient_context"]
    signal_calls = [item for item in calls if item[1] == "signal_context"]
    assert len(patient_calls) == 1
    assert len(signal_calls) == 2
    reused = [tab["id"] for tab in second.context_tabs if tab.get("scope") == "patient_context"]
    assert reused == patient_ids

    calls.clear()
    changed = _start(
        tmp_path,
        signal_id="uploaded:demo/three",
        context_tabs_fn=context_tabs_fn,
        evaluate_fn=_evaluate_with("DxB"),
        context_cache_root=cache_root,
        patient_records=_records(value=2.0),
    )
    assert any(item[1] == "patient_context" for item in calls)
    changed_ids = [tab["id"] for tab in changed.context_tabs if tab.get("scope") == "patient_context"]
    assert changed_ids != patient_ids

    clear_case_sessions()
    clear_memory()
    calls.clear()
    reloaded = _start(
        tmp_path,
        signal_id="uploaded:demo/four",
        context_tabs_fn=context_tabs_fn,
        evaluate_fn=_evaluate_with("DxC"),
        context_cache_root=cache_root,
        patient_records=_records(value=2.0),
    )
    assert not any(item[1] == "patient_context" for item in calls)
    assert any(item[1] == "signal_context" for item in calls)
    assert [tab["id"] for tab in reloaded.context_tabs if tab.get("scope") == "patient_context"] == changed_ids


def _tab_inputs(tmp_path: Path) -> dict[str, dict[str, str]]:
    from app.cache_keys import (
        agent_prompt_version,
        build_context_tabs_inputs,
        connection_model_id,
    )
    from app.cache_resolve import signal_content_for
    from app.context_tabs_cache import graph_version_token
    from app.patient_records import stored_records
    from ecgpipeline.content_hash import cache_key_hash
    from reasoning.context_tabs import CONTEXT_TABS_AGENT, context_tabs_llm

    graph = nx.DiGraph()
    version = graph_version_token(graph_path="tiny.graphml", graph_root=tmp_path, graph=graph)
    _llm, model_id = context_tabs_llm({})
    if not str(model_id or "").strip():
        model_id = connection_model_id("diagnosis_reasoning", fallback="diagnosis_reasoning")
    prompt_version = agent_prompt_version("reasoning", CONTEXT_TABS_AGENT)
    records_hash = cache_key_hash(stored_records(_records()))
    content = signal_content_for("uploaded:demo/case")
    patient = build_context_tabs_inputs(
        kind="patient_context",
        kb_hash=version,
        model_id=model_id,
        prompt_version=prompt_version,
        records_hash=records_hash,
        signal_content="-",
        mapped_context_hash="-",
        candidates="-",
    )
    mapped = cache_key_hash({})

    def signal(candidates: str) -> dict[str, str]:
        return build_context_tabs_inputs(
            kind="signal_context",
            kb_hash=version,
            model_id=model_id,
            prompt_version=prompt_version,
            records_hash="-",
            signal_content=content,
            mapped_context_hash=mapped,
            candidates=candidates,
        )

    return {
        "patient_context": patient,
        "signal_context": signal("DxA"),
        "signal_context_empty": signal("-"),
    }


def _tab_keys(tmp_path: Path) -> dict[str, str]:
    from app.cache_keys import context_tabs_key

    return {name: context_tabs_key(row) for name, row in _tab_inputs(tmp_path).items()}


def _plant_tabs(cache_root: Path, keys: dict[str, str], *, tabs: list, status: str | None) -> None:
    import json

    from symptom_detection.rule_cache import safe_component

    path = cache_root / f"{safe_component('p1')}.json"
    entries = {}
    for kind, token in keys.items():
        stored_kind = "signal_context" if kind.startswith("signal_context") else kind
        row = {"kind": stored_kind, "tabs": tabs}
        if status is not None:
            row["status"] = status
        entries[token] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 2, "entries": entries}), encoding="utf-8")
    clear_memory()


def test_legacy_empty_tabs_rebuild_and_ok_empty_is_a_hit(tmp_path: Path):
    cache_root = tmp_path / "ctx-cache"
    keys = _tab_keys(tmp_path)
    calls: list[str] = []

    def boom(_session: CaseSession, request: dict):
        calls.append(str(request["kind"]))
        raise AssertionError("context model should not be called")

    def rebuild(_session: CaseSession, request: dict):
        calls.append(str(request["kind"]))
        request["on_tab"]({"id": request["kind"], "title": request["kind"], "blocks": []})
        return {"status": "finished"}

    _plant_tabs(cache_root, keys, tabs=[], status=None)
    rebuilt = _start(tmp_path, context_tabs_fn=rebuild, context_cache_root=cache_root)
    assert set(calls) == {"patient_context", "signal_context"}
    assert {tab.get("id") for tab in rebuilt.context_tabs} >= {"patient_context", "signal_context"}

    clear_case_sessions()
    clear_memory()
    calls.clear()
    _plant_tabs(cache_root, keys, tabs=[{"id": "kept", "title": "Kept", "blocks": []}], status=None)
    legacy_hit = _start(tmp_path, context_tabs_fn=boom, context_cache_root=cache_root)
    assert calls == []
    assert any(tab.get("id") == "kept" for tab in legacy_hit.context_tabs)

    clear_case_sessions()
    clear_memory()
    calls.clear()
    for kind, row in _tab_inputs(tmp_path).items():
        stored_kind = "signal_context" if kind.startswith("signal_context") else kind
        store_tabs("p1", row, stored_kind, [], cache_root, signal_id="uploaded:demo/case")
    empty_ok = _start(tmp_path, context_tabs_fn=boom, context_cache_root=cache_root)
    assert calls == []
    assert empty_ok.context_tabs == []
    assert lookup_tabs("p1", keys["patient_context"], cache_root) == []


def test_failed_call_writes_no_cache_entry(tmp_path: Path):
    calls: list[str] = []

    def boom(_session: CaseSession, request: dict):
        calls.append(str(request["kind"]))
        raise RuntimeError("context failed")

    cache_root = tmp_path / "ctx-cache"
    failed = _start(tmp_path, context_tabs_fn=boom, context_cache_root=cache_root)
    assert failed.stages["context"]["state"] == "error"
    assert failed.stages["context"]["detail"]["error"] == "context failed"
    assert failed.context_tabs == []
    calls.clear()

    def ok(_session: CaseSession, request: dict):
        calls.append(str(request["kind"]))
        request["on_tab"]({"id": request["kind"], "title": request["kind"], "blocks": []})
        return {}

    clear_case_sessions()
    clear_memory()
    retry = _start(
        tmp_path,
        signal_id="uploaded:demo/retry",
        context_tabs_fn=ok,
        context_cache_root=cache_root,
    )
    assert "patient_context" in calls
    assert retry.stages["context"]["state"] == "done"


def test_index_pending_before_context_ready_after_and_page_without_run(tmp_path: Path):
    hold = threading.Event()
    started = threading.Event()

    def context_tabs_fn(_session: CaseSession, request: dict):
        started.set()
        assert hold.wait(timeout=2)
        request["on_tab"]({"id": request["kind"], "title": request["kind"], "blocks": []})
        return {}

    session = _start(tmp_path, context_tabs_fn=context_tabs_fn, synchronous=False)
    assert started.wait(timeout=2)
    pending = build_wiki_index(nx.DiGraph(), stages=session.stages, context_tabs=session.context_tabs)
    index_row = next(row for row in pending if row["type"] == "patient_context" and row["id"] == "index")
    assert index_row["status"] == "pending"
    assert index_row["stage"] == "context"
    hold.set()
    assert session._context_done.wait(timeout=2)
    ready = build_wiki_index(nx.DiGraph(), stages=session.stages, context_tabs=session.context_tabs)
    index_ready = next(row for row in ready if row["type"] == "patient_context" and row["id"] == "index")
    assert index_ready["status"] == "ready"
    page = build_page(
        "patient_context",
        "patient_context",
        graph=nx.DiGraph(),
        context_tabs=session.context_tabs,
    )
    assert page["type"] == "patient_context"
    assert page["id"] == "patient_context"


def test_wiki_http_serves_session_tabs_without_reasoning_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.main import app

    graphs = tmp_path / "graphs"
    graphs.mkdir()
    graph_file = graphs / "tiny.graphml"
    nx.write_graphml(nx.DiGraph(), graph_file)
    monkeypatch.setattr("app.config.settings.graph_root", graphs)
    monkeypatch.setattr("app.wiki_service.settings.graph_root", graphs)

    def context_tabs_fn(_session: CaseSession, request: dict):
        kind = str(request["kind"])
        ident = "labs" if kind == "patient_context" else "mapped"
        request["on_tab"]({"id": ident, "title": "Labs" if ident == "labs" else "Mapped", "blocks": [{"id": "t", "kind": "text", "text": "ok"}]})
        return {}

    session = _start(
        tmp_path,
        graph_path="tiny.graphml",
        graph_root=graphs,
        context_tabs_fn=context_tabs_fn,
    )
    client = TestClient(app)
    index = client.get("/api/wiki/index", params={"graph": "tiny.graphml", "session": session.id})
    assert index.status_code == 200
    rows = index.json()
    assert any(row["type"] == "patient_context" and row["id"] == "labs" for row in rows)
    page = client.get(
        "/api/wiki/patient_context/labs",
        params={"graph": "tiny.graphml", "session": session.id},
    )
    assert page.status_code == 200
    assert page.json()["title"] == "Labs"
    assert page.json().get("run") is None


def test_unavailable_page_when_context_stage_failed(tmp_path: Path):
    def boom(_session: CaseSession, request: dict):
        raise RuntimeError("context failed")

    session = _start(tmp_path, context_tabs_fn=boom)
    detail = (session.stages.get("context") or {}).get("detail") or {}
    reason = str(detail.get("error") or "")
    page = build_context_tab_page(
        "index",
        page_type=SIGNAL_CONTEXT_PAGE_TYPE,
        tabs=session.context_tabs,
        unavailable=True,
        context_error=reason,
    )
    texts = [str(block.get("text") or "") for block in page.get("blocks") or []]
    assert "context failed" in texts
    assert UNAVAILABLE_TAB_TEXT not in texts
    assert events_since(session.id)


def test_wiki_index_shows_mapping_when_context_errored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.main import app
    from app.patient_assignment_cache import save_assignment_cache

    graphs = tmp_path / "graphs"
    graphs.mkdir()
    graph_file = graphs / "tiny.graphml"
    nx.write_graphml(nx.DiGraph(), graph_file)
    monkeypatch.setattr("app.config.settings.graph_root", graphs)
    monkeypatch.setattr("app.wiki_service.settings.graph_root", graphs)
    monkeypatch.setattr("app.patient_assignment_cache.CACHE_DIR", tmp_path / "assign-cache")
    save_assignment_cache(
        "tiny.graphml",
        "p1",
        "uploaded:demo/case",
        [{
            "node_name": "age",
            "label": "age",
            "value": 64,
            "quotes": ["Age 64 years"],
            "spans": [],
            "status": "found",
        }],
        records={"labs": [], "meds": [], "visits": []},
        flagged=[],
    )

    def boom(_session: CaseSession, request: dict):
        return {"tabs": [], "status": "error", "error": "no extra tabs this time"}

    session = _start(
        tmp_path,
        graph_path="tiny.graphml",
        graph_root=graphs,
        context_tabs_fn=boom,
        assign_fn=lambda _s: {"assignments": [{"node_name": "age", "value": 64, "quotes": ["Age 64 years"]}]},
    )
    assert session.stages["context"]["state"] == "error"
    client = TestClient(app)
    page = client.get(
        "/api/wiki/patient_context/index",
        params={"graph": "tiny.graphml", "session": session.id},
    )
    assert page.status_code == 200
    body = page.json()
    table = next(block for block in body["blocks"] if block.get("kind") == "table")
    assert table["rows"][0]["node"] == "age"
    assert table["rows"][0]["value"] == 64
    assert table["rows"][0]["quote"] == "Age 64 years"
    texts = [str(block.get("text") or "") for block in body["blocks"] if block.get("kind") == "text"]
    assert "no extra tabs this time" in texts
    assert session.context_tabs == []


def _counting_tabs(calls: list[str]):
    def context_tabs_fn(_session: CaseSession, request: dict):
        calls.append(str(request["kind"]))
        request["on_tab"]({"id": request["kind"], "title": request["kind"], "blocks": []})
        return {}

    return context_tabs_fn


def test_same_inputs_hit_and_model_change_misses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache_root = tmp_path / "ctx-cache"
    calls: list[str] = []
    monkeypatch.setattr("reasoning.context_tabs.context_tabs_llm", lambda _request: (None, "model-a"))
    monkeypatch.setattr("app.cache_keys.connection_model_id", lambda *_args, **_kwargs: "model-a")
    _start(tmp_path, context_tabs_fn=_counting_tabs(calls), context_cache_root=cache_root)
    assert calls == ["patient_context", "signal_context"]
    clear_case_sessions()
    clear_memory()
    calls.clear()
    _start(tmp_path, context_tabs_fn=_counting_tabs(calls), context_cache_root=cache_root)
    assert calls == []

    clear_case_sessions()
    clear_memory()
    calls.clear()
    monkeypatch.setattr("reasoning.context_tabs.context_tabs_llm", lambda _request: (None, "model-b"))
    monkeypatch.setattr("app.cache_keys.connection_model_id", lambda *_args, **_kwargs: "model-b")
    _start(tmp_path, context_tabs_fn=_counting_tabs(calls), context_cache_root=cache_root)
    assert set(calls) == {"patient_context", "signal_context"}


def test_passed_in_llm_model_is_part_of_the_key() -> None:
    from reasoning.context_tabs import context_tabs_llm

    class _Llm:
        model_name = "from-request"

    _llm, model_id = context_tabs_llm({"llm": _Llm()})
    assert model_id == "from-request"


def test_builtin_llm_model_misses_when_it_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache_root = tmp_path / "ctx-cache"
    calls: list[str] = []

    class _Llm:
        def __init__(self, name: str) -> None:
            self.model_name = name

    monkeypatch.setattr("reasoning.context_tabs._llm_for_builtin", lambda: _Llm("builtin-a"))
    _start(tmp_path, context_tabs_fn=_counting_tabs(calls), context_cache_root=cache_root)
    assert calls
    clear_case_sessions()
    clear_memory()
    calls.clear()
    monkeypatch.setattr("reasoning.context_tabs._llm_for_builtin", lambda: _Llm("builtin-b"))
    _start(tmp_path, context_tabs_fn=_counting_tabs(calls), context_cache_root=cache_root)
    assert "patient_context" in calls


def test_records_candidates_values_and_agent_miss_prompt_text_and_documents_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_root = tmp_path / "ctx-cache"
    calls: list[str] = []
    monkeypatch.setattr("reasoning.context_tabs.context_tabs_llm", lambda _request: (None, "model-a"))
    monkeypatch.setattr("app.cache_keys.connection_model_id", lambda *_args, **_kwargs: "model-a")
    _start(tmp_path, context_tabs_fn=_counting_tabs(calls), context_cache_root=cache_root)
    clear_case_sessions()
    clear_memory()
    calls.clear()
    monkeypatch.setattr(
        "reasoning.context_tabs.context_tab_prompt_text",
        lambda *_args, **_kwargs: "prompt text is not in the key",
    )
    monkeypatch.setattr(
        "app.patients.documents_for_signal",
        lambda *_args, **_kwargs: [{"name": "other.txt", "text": "different"}],
    )
    _start(tmp_path, context_tabs_fn=_counting_tabs(calls), context_cache_root=cache_root)
    assert calls == []

    clear_case_sessions()
    clear_memory()
    calls.clear()
    monkeypatch.setattr("reasoning.context_tabs.CONTEXT_TABS_AGENT", "V9")
    _start(
        tmp_path,
        context_tabs_fn=_counting_tabs(calls),
        context_cache_root=cache_root,
        signal_id="uploaded:demo/agent",
    )
    assert "patient_context" in calls

    clear_case_sessions()
    clear_memory()
    calls.clear()
    monkeypatch.setattr("reasoning.context_tabs.CONTEXT_TABS_AGENT", "V8")
    _start(
        tmp_path,
        context_tabs_fn=_counting_tabs(calls),
        context_cache_root=cache_root,
        signal_id="uploaded:demo/records",
        patient_records=_records(value=9.0),
    )
    assert "patient_context" in calls

    clear_case_sessions()
    clear_memory()
    calls.clear()
    _start(
        tmp_path,
        context_tabs_fn=_counting_tabs(calls),
        context_cache_root=cache_root,
        signal_id="uploaded:demo/candidates",
        evaluate_fn=_evaluate_with("DxOther"),
    )
    assert "signal_context" in calls

    clear_case_sessions()
    clear_memory()
    calls.clear()
    _start(
        tmp_path,
        context_tabs_fn=_counting_tabs(calls),
        context_cache_root=cache_root,
        signal_id="uploaded:demo/values",
        assign_fn=lambda _s: {"assignments": [{"node_name": "age", "value": 70}]},
    )
    assert "signal_context" in calls


def test_signal_request_has_no_records(tmp_path: Path):
    from app.patient_records import empty_records
    from reasoning.context_tabs import list_records_payload

    seen: list[dict] = []

    def context_tabs_fn(_session: CaseSession, request: dict):
        seen.append(dict(request))
        request["on_tab"]({"id": request["kind"], "title": request["kind"], "blocks": []})
        return {}

    _start(tmp_path, context_tabs_fn=context_tabs_fn)
    signal = next(row for row in seen if row["kind"] == "signal_context")
    covered = {"graph", "prompt", "on_tab", "run_dir", "llm", "kind", "mapped_context", "candidates"}
    assert "records" not in signal
    assert set(signal) <= covered
    patient = next(row for row in seen if row["kind"] == "patient_context")
    assert "records" in patient
    payload = json.loads(list_records_payload(empty_records(), "labs"))
    assert payload["count"] == 0
