"""STA-185 / W6b: context-tab ranking, code-filled blocks, AI1 text check."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.patient_assignment import _MAX_DOCUMENT_CHARS
from graph_building.run_state import thaw
from reasoning.context_tabs import (
    CONTEXT_TABS_PAGE_TYPE,
    fill_block,
    list_records_payload,
    load_context_tabs,
    ranked_metrics,
    run_context_tabs_worker,
    save_context_tabs,
    worker_document_groups,
)
from reasoning.run_package import execute_v5_turn_loop
from reasoning.turn_loop import TurnLoopResult
from reasoning.generated_text import present_wiki_page
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, seed_zero_beat_run
from reasoning.run_state import CASE_STORE, discard_reasoning_run_state
from reasoning.wiki_pages import WikiPageNotFound, build_page, clear_wiki_page_cache

client = TestClient(app)


def _records() -> dict:
    return {
        "labs": [
            {
                "metric": "potassium",
                "value": 3.8,
                "unit": "mmol/L",
                "date": "2019-06-15",
                "quote": "k",
                "span": {"doc_id": "labs.txt", "start": 0, "end": 1},
            },
            {
                "metric": "potassium",
                "value": 4.1,
                "unit": "mmol/L",
                "date": "2020-01-02",
                "quote": "k2",
                "span": {"doc_id": "labs.txt", "start": 2, "end": 4},
            },
            {
                "metric": "glucose",
                "value": 5.2,
                "unit": "mmol/L",
                "date": "2019-06-15",
                "quote": "g",
                "span": {"doc_id": "labs.txt", "start": 4, "end": 6},
            },
            {
                "metric": "creatinine",
                "value": 1.1,
                "unit": "mg/dL",
                "date": "2019-08-01",
                "quote": "c",
                "span": {"doc_id": "labs.txt", "start": 6, "end": 8},
            },
        ],
        "meds": [
            {
                "drug": "demo-drug",
                "dose": "5 mg",
                "start": "2019-01-02",
                "stop": "2019-02-20",
                "quote": "m",
                "span": {"doc_id": "meds.txt", "start": 0, "end": 1},
            }
        ],
        "visits": [],
    }


def _kb() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Hyperkalemia", type="Diagnosis", Name="Hyperkalemia")
    graph.add_node("Hypokalemia", type="Diagnosis", Name="Hypokalemia")
    graph.add_node("Long_QT", type="Diagnosis", Name="Long QT")
    graph.add_node("potassium", type="Patient", Name="Potassium", subject_key="potassium")
    graph.add_node("creatinine", type="Patient", Name="Creatinine", subject_key="creatinine")
    graph.add_node("glucose", type="Patient", Name="Glucose", subject_key="glucose")
    graph.add_node("age", type="Patient")
    graph.add_node("k_high_rule", type="Rule", formula="potassium >= 5.5")
    graph.add_node("k_low_rule", type="Rule", formula="potassium <= 3.5")
    graph.add_node("cr_rule", type="Rule", formula="creatinine >= 1.5")
    graph.add_node("long_qt_rule", type="Rule", formula="age > 0")
    graph.add_edge("potassium", "k_high_rule", relationship="triggers")
    graph.add_edge("k_high_rule", "Hyperkalemia", relationship="results_in")
    graph.add_edge("potassium", "k_low_rule", relationship="triggers")
    graph.add_edge("k_low_rule", "Hypokalemia", relationship="results_in")
    graph.add_edge("creatinine", "cr_rule", relationship="triggers")
    graph.add_edge("cr_rule", "Hyperkalemia", relationship="results_in")
    graph.add_edge("age", "long_qt_rule", relationship="triggers")
    graph.add_edge("long_qt_rule", "Long_QT", relationship="results_in")
    return graph


def _case() -> dict:
    return {
        "schema_version": 1,
        "candidates": [
            {"id": "Hyperkalemia"},
            {"id": "Hypokalemia"},
            {"id": "Long_QT"},
        ],
        "reads": {"diagnoses": {"Hyperkalemia": {}, "Hypokalemia": {}, "Long_QT": {}}},
        "patient_records": _records(),
    }


def test_ranked_metrics_linked_first():
    rows = ranked_metrics(_kb(), _case(), _records())
    names = [item["metric"] for item in rows]
    assert names[0] == "potassium"
    assert names[1] == "creatinine"
    assert names[-1] == "glucose"
    by_name = {item["metric"]: item for item in rows}
    assert by_name["potassium"]["linked_trees"] == 2
    assert by_name["creatinine"]["linked_trees"] == 1
    assert by_name["glucose"]["linked_trees"] == 0


def test_list_records_omits_values():
    payload = json.loads(list_records_payload(_records(), "labs", "potassium"))
    blob = json.dumps(payload)
    assert "3.8" not in blob
    assert "4.1" not in blob
    assert payload["count"] == 2
    assert payload["date_range"] == ["2019-06-15", "2020-01-02"]
    assert payload["metrics"][0]["ids"] == ["lab:0", "lab:1"]


def test_unknown_metric_lists_valid_ids():
    block, err = fill_block(
        {"kind": "table", "metric": "ghost"},
        records=_records(),
        case=_case(),
        graph=_kb(),
        used_ids=set(),
    )
    assert block is None
    assert err is not None
    assert err.startswith("Error: metric:")
    assert "potassium" in err
    assert "Allowed:" in err


def test_text_block_wrong_number_rejected_by_ai1():
    block, err = fill_block(
        {"kind": "text", "text": "[K](patient:potassium) 9.9"},
        records=_records(),
        case=_case(),
        graph=_kb(),
        used_ids=set(),
    )
    assert block is None
    assert err is not None
    assert "9.9" in err
    assert "3.8" in err or "4.1" in err


def test_scripted_agent_table_and_trend_match_records(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "tabs")
    records = _records()
    with state.write("case-records") as tx:
        case = dict(thaw(tx.current(CASE_STORE)) or {})
        case["candidates"] = _case()["candidates"]
        case["patient_records"] = records
        tx.replace(CASE_STORE, case)
    llm = ScriptedChatModel(
        responses=[
            ai_tool_call("ranked_metrics", {}, call_id="c1"),
            ai_tool_call("list_records", {"kind": "labs", "metric": "potassium"}, call_id="c2"),
            ai_tool_call(
                "propose_tab",
                {
                    "title": "Potassium history",
                    "blocks": [
                        {"kind": "table", "metric": "potassium"},
                        {"kind": "trend", "metric": "potassium"},
                    ],
                },
                call_id="c3",
            ),
            ai_tool_call("finish_tabs", {}, call_id="c4"),
            ai_stop("done"),
        ]
    )
    try:
        outcome = run_context_tabs_worker(
            state,
            llm=llm,
            model_name="scripted-fake",
            graph=_kb(),
            records=records,
        )
        assert outcome.status == "finished"
        tabs = load_context_tabs(state)["tabs"]
        assert len(tabs) == 1
        assert tabs[0]["title"] == "Potassium history"
        kinds = [block["kind"] for block in tabs[0]["blocks"]]
        assert kinds == ["table", "trend"]
        table = tabs[0]["blocks"][0]
        values = [row["value"] for row in table["rows"]]
        assert values == [3.8, 4.1]
        assert table["rows"][0]["span"] == {"doc_id": "labs.txt", "start": 0, "end": 1}
        trend = tabs[0]["blocks"][1]
        assert [point["value"] for point in trend["points"]] == [3.8, 4.1]
        page = build_page(
            CONTEXT_TABS_PAGE_TYPE,
            tabs[0]["id"],
            graph=_kb(),
            run_dir=state.run_dir,
        )
        assert page["type"] == CONTEXT_TABS_PAGE_TYPE
        assert page["title"] == "Potassium history"
        index = build_page(CONTEXT_TABS_PAGE_TYPE, "index", graph=_kb(), run_dir=state.run_dir)
        assert index["title"] == "Patient context"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_split_only_for_disjoint_large_document_sets():
    short = _records()
    groups = worker_document_groups(short)
    assert len(groups) == 1
    assert groups[0]["item"] == "tabs"
    bulky = {
        "labs": [
            {
                "metric": "potassium",
                "value": 3.8,
                "unit": "mmol/L",
                "date": "2019-06-15",
                "quote": "L" * _MAX_DOCUMENT_CHARS,
                "span": {"doc_id": "labs.txt", "start": 0, "end": 1},
            }
        ],
        "meds": [
            {
                "drug": "demo-drug",
                "dose": "5 mg",
                "start": "2019-01-02",
                "stop": "2019-02-20",
                "quote": "M" * _MAX_DOCUMENT_CHARS,
                "span": {"doc_id": "meds.txt", "start": 0, "end": 1},
            }
        ],
        "visits": [],
    }
    split = worker_document_groups(bulky)
    assert len(split) == 2
    items = {group["item"] for group in split}
    assert items == {"labs", "meds"}


def test_patient_context_unknown_tab_raises():
    graph = _kb()
    with pytest.raises(WikiPageNotFound) as exc:
        build_page(CONTEXT_TABS_PAGE_TYPE, "missing", graph=graph, case=_case())
    assert exc.value.as_detail() == {"type": CONTEXT_TABS_PAGE_TYPE, "id": "missing"}


def test_clinician_page_keeps_code_filled_blocks(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "present")
    save_context_tabs(
        state,
        [
            {
                "id": "potassium_history",
                "title": "Potassium history",
                "blocks": [
                    {
                        "id": "potassium",
                        "kind": "table",
                        "metric": "potassium",
                        "columns": ["date", "value", "unit"],
                        "rows": [{"date": "2019-06-15", "value": 3.8, "unit": "mmol/L"}],
                    }
                ],
            }
        ],
    )
    try:
        page = build_page(
            "Patient context",
            "potassium_history",
            graph=_kb(),
            run_dir=state.run_dir,
        )
        shown = present_wiki_page(page, audience="clinician")
        assert shown["blocks"][0]["kind"] == "table"
        assert shown["blocks"][0]["rows"][0]["value"] == 3.8
    finally:
        discard_reasoning_run_state(state.run_dir)
        clear_wiki_page_cache()


def test_wiki_http_patient_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    graph_file = graphs / "wiki.graphml"
    nx.write_graphml(_kb(), graph_file)
    monkeypatch.setattr("app.config.settings.graph_root", graphs)
    monkeypatch.setattr("app.wiki_service.settings.graph_root", graphs)
    state, _fixture = seed_zero_beat_run(tmp_path / "http-tabs")
    save_context_tabs(
        state,
        [{"id": "labs", "title": "Labs", "blocks": [{"id": "labs", "kind": "table", "rows": []}]}],
    )
    monkeypatch.setattr(
        "app.wiki_service._run_dir",
        lambda run: state.run_dir,
    )
    try:
        ok = client.get(
            "/api/wiki/patient_context/labs",
            params={"graph": "wiki.graphml", "run": "http-tabs"},
        )
        assert ok.status_code == 200
        assert ok.json()["title"] == "Labs"
        missing = client.get(
            "/api/wiki/patient_context/nope",
            params={"graph": "wiki.graphml", "run": "http-tabs"},
        )
        assert missing.status_code == 404
    finally:
        discard_reasoning_run_state(state.run_dir)
        clear_wiki_page_cache()


def test_session_tabs_skip_context_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state, _fixture = seed_zero_beat_run(tmp_path / "skip-tabs")
    tabs = [{"id": "labs", "title": "Labs", "scope": "patient_context", "blocks": []}]
    save_context_tabs(state, tabs)
    with state.write("session-tabs") as tx:
        case = dict(thaw(tx.current(CASE_STORE)) or {})
        case["context_tabs"] = {"tabs": tabs, "from_session": True}
        tx.replace(CASE_STORE, case)
    called: list[str] = []

    def boom(*_args, **_kwargs):
        called.append("phase")
        raise AssertionError("context tabs phase should be skipped")

    monkeypatch.setattr("reasoning.run_package.run_context_tabs_phase", boom)
    monkeypatch.setattr("reasoning.run_package.run_signal_check_phase", lambda *_a, **_k: None)
    monkeypatch.setattr("reasoning.run_package.run_qualifier_eval_phase", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "reasoning.run_package.run_turn_loop",
        lambda *_a, **_k: TurnLoopResult(stopped_reason="ok"),
    )
    monkeypatch.setattr("reasoning.run_package.apply_ledger_fallback_report_if_needed", lambda *_a, **_k: None)
    try:
        execute_v5_turn_loop(
            state,
            llm=ScriptedChatModel(responses=[ai_stop("done")]),
            model_name="scripted-fake",
            graph=_kb(),
        )
        assert called == []
        assert load_context_tabs(state)["tabs"][0]["id"] == "labs"
    finally:
        discard_reasoning_run_state(state.run_dir)
