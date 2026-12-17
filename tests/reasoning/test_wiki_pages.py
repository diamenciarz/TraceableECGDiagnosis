"""STA-171 / W2: typed wiki pages from the KB and frozen case store."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from reasoning.refs import parse_ref
from reasoning.run_state import CASE_STORE, FROZEN_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.read_tools import inspect_diagnosis
from reasoning.wiki_pages import (
    PAGE_TYPE_ALIASES,
    WikiPageNotFound,
    build_page,
    clear_wiki_page_cache,
    normalize_page_type,
)
from tests.reasoning.test_read_tools import _case, _graph

client = TestClient(app)


def _wiki_graph() -> nx.DiGraph:
    graph = _graph()
    graph.add_node("Bundle_Branch_Block", type="Diagnosis", Name="Bundle branch block")
    graph.add_edge(
        "Right_Bundle_Branch_Block",
        "Bundle_Branch_Block",
        relationship="subtype_of",
        relation="subtype_of",
    )
    return graph


def _block_ids(page: dict) -> list[str]:
    return [str(block.get("id") or "") for block in page.get("blocks") or []]


def _blocks_of(page: dict, kind: str) -> list[dict]:
    return [block for block in page.get("blocks") or [] if block.get("kind") == kind]


def test_patient_wiki_page_links_document_with_span_highlights():
    graph = _wiki_graph()
    case = _case()
    case = dict(case)
    case["patient_assignments"] = {
        "age": {
            "quotes": ["Check QT interval."],
            "spans": [{"doc_id": "referral_note.txt", "start": 6, "end": 8}],
        }
    }
    page = build_page("patient", "age", graph=graph, case=case)
    items = [
        item
        for block in _blocks_of(page, "links")
        for item in (block.get("items") or [])
        if isinstance(item, dict) and item.get("type") == "document"
    ]
    assert items
    assert items[0]["id"] == "referral_note"
    assert items[0]["highlights"] == [{"start": 6, "end": 8}]


def test_wiki_page_each_type_from_fixture_kb_and_frozen_case():
    graph = _wiki_graph()
    case = _case()
    pages = {
        "diagnosis": build_page("diagnosis", "Right_Bundle_Branch_Block", graph=graph, case=case),
        "rule": build_page("rule", "Wide_QRS_Rule", graph=graph, case=case),
        "feature": build_page("feature", "qrs_duration_lead_V1", graph=graph, case=case),
        "patient": build_page("patient", "age", graph=graph, case=case),
        "document": build_page("document", "referral_note", graph=graph, case=case),
        "source": build_page("source", "Guide/V1/3", graph=graph, case=case),
        "signal": build_page("signal", "signal", graph=graph, case=case),
        "graph": build_page("graph", "graph", graph=graph, case=case),
    }
    assert pages["diagnosis"]["type"] == "diagnosis"
    assert pages["diagnosis"]["id"] == "Right_Bundle_Branch_Block"
    assert _blocks_of(pages["diagnosis"], "facts")
    assert _blocks_of(pages["diagnosis"], "links")
    assert _blocks_of(pages["diagnosis"], "rule_result")
    assert pages["rule"]["blocks"]
    assert _blocks_of(pages["rule"], "rule_result")
    assert _blocks_of(pages["feature"], "value")
    assert _blocks_of(pages["patient"], "value")
    assert _blocks_of(pages["document"], "document_span")
    assert pages["source"]["id"] == "Guide/V1/3"
    assert _blocks_of(pages["signal"], "widget")
    assert _blocks_of(pages["graph"], "widget")
    case_kinds = {"diagnosis", "rule", "feature", "patient", "document", "signal"}
    for kind in case_kinds:
        case_blocks = [block for block in pages[kind]["blocks"] or [] if block.get("from_case")]
        if kind in {"diagnosis", "rule", "feature", "patient", "document"}:
            assert case_blocks
    known = set(graph.nodes) | {
        "Right_Bundle_Branch_Block",
        "Wide_QRS_Rule",
        "qrs_duration_lead_V1",
        "age",
        "referral_note",
        "Guide/V1/3",
        "signal",
        "graph",
        "uploaded:demo/rbbb",
    }
    for page in pages.values():
        for block_id in _block_ids(page):
            assert block_id
            assert block_id in known or block_id in set(graph.nodes)


def test_feature_wiki_value_block_includes_median():
    graph = _wiki_graph()
    case = _case()
    page = build_page("feature", "qrs_duration_lead_V1", graph=graph, case=case)
    value_blocks = _blocks_of(page, "value")
    assert value_blocks
    payload = value_blocks[0].get("value")
    assert isinstance(payload, dict)
    assert "median" in payload
    assert isinstance(payload["median"], (int, float))


def test_kb_only_diagnosis_page_has_no_from_case_blocks():
    graph = _wiki_graph()
    page = build_page("diagnosis", "Right_Bundle_Branch_Block", graph=graph)
    assert not any(block.get("from_case") for block in page["blocks"] or [])


def test_wiki_block_ids_are_node_ids():
    graph = _wiki_graph()
    page = build_page("diagnosis", "Right_Bundle_Branch_Block", graph=graph)
    assert page["id"] in _block_ids(page)
    for block in page["blocks"]:
        assert block["id"]
        assert block["id"] in set(graph.nodes) or block["id"] == page["id"]


def test_wiki_kb_page_cache_hits_same_mtime_and_misses_after_change():
    clear_wiki_page_cache()
    graph = _wiki_graph()
    first = build_page(
        "diagnosis",
        "Right_Bundle_Branch_Block",
        graph=graph,
        graph_path="fixture/Graph.graphml",
        graph_mtime=10.0,
    )
    graph.nodes["Right_Bundle_Branch_Block"]["Name"] = "Changed title"
    cached = build_page(
        "diagnosis",
        "Right_Bundle_Branch_Block",
        graph=graph,
        graph_path="fixture/Graph.graphml",
        graph_mtime=10.0,
    )
    assert cached["title"] == first["title"]
    missed = build_page(
        "diagnosis",
        "Right_Bundle_Branch_Block",
        graph=graph,
        graph_path="fixture/Graph.graphml",
        graph_mtime=11.0,
    )
    assert missed["title"] == "Changed title"
    clear_wiki_page_cache()


def test_wiki_case_page_uses_frozen_values_not_live(tmp_path: Path):
    graph = _wiki_graph()
    frozen_case = _case()
    live_case = copy.deepcopy(frozen_case)
    live_patient = (live_case.get("reads") or {}).get("patient") or {}
    live_patient["age"] = {**dict(live_patient.get("age") or {}), "id": "age", "present": True, "value": 99}
    live_case.setdefault("reads", {})["patient"] = live_patient
    state = ReasoningRunState.load(tmp_path / "wiki-run")
    try:
        with state.write("seed") as tx:
            tx.replace(CASE_STORE, live_case)
            tx.replace(
                FROZEN_STORE,
                {
                    "schema_version": 1,
                    "frozen": True,
                    "pending": [],
                    "reeval": {"signal_check": False, "trees": {}},
                    "case": frozen_case,
                    "ledger": {},
                    "overrides": {},
                    "facts": {},
                },
            )
        page = build_page("patient", "age", graph=graph, run_dir=state.run_dir)
        values = [block.get("value") for block in _blocks_of(page, "value")]
        assert 72 in values
        assert 99 not in values
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_page_type_aliases_map_onto_the_canonical_kinds():
    assert PAGE_TYPE_ALIASES["ecg"] == "feature"
    assert PAGE_TYPE_ALIASES["patient_value"] == "patient"
    assert PAGE_TYPE_ALIASES["patient document"] == "document"
    assert normalize_page_type("ECG Feature") == "feature"
    assert normalize_page_type("signal-context") == "signal_context"
    with pytest.raises(WikiPageNotFound) as exc:
        normalize_page_type("widget")
    assert exc.value.page_type == "widget"


def test_diagnosis_case_facts_are_the_inspect_payload_fields():
    """Wiki case facts are the inspect_diagnosis keys, not a second source of truth."""
    graph = _wiki_graph()
    case = _case()
    payload = json.loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"]))
    dx = payload["diagnoses"][0]
    page = build_page("diagnosis", "Right_Bundle_Branch_Block", graph=graph, case=case)
    facts = {
        item["key"]: item["value"]
        for block in _blocks_of(page, "facts")
        if block.get("from_case")
        for item in (block.get("items") or [])
        if isinstance(item, dict) and item.get("key")
    }
    for key in ("math_status", "scope", "preclose_reason"):
        if dx.get(key) not in (None, "", []):
            assert facts[key] == dx[key]
    if dx.get("missing_patient"):
        assert facts["missing_patient"] == list(dx.get("missing_patient") or [])
    inspect_ids: list[str] = []
    for rule in dx.get("rules") or []:
        if not isinstance(rule, dict):
            continue
        parsed = parse_ref(rule.get("ref"))
        ident = parsed.id if parsed is not None else str(rule.get("id") or "").strip()
        if ident:
            inspect_ids.append(ident)
    wiki_ids = [
        str(block.get("id") or "")
        for block in _blocks_of(page, "rule_result")
        if block.get("from_case")
    ]
    assert wiki_ids == inspect_ids


def test_wiki_unknown_id_raises_type_and_id():
    graph = _wiki_graph()
    with pytest.raises(WikiPageNotFound) as exc:
        build_page("diagnosis", "Missing_Dx", graph=graph)
    assert exc.value.as_detail() == {"type": "diagnosis", "id": "Missing_Dx"}


def test_wiki_http_get_and_unknown_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    graph_file = graphs / "wiki.graphml"
    http_graph = nx.DiGraph()
    http_graph.add_node("Right_Bundle_Branch_Block", type="Diagnosis", Name="Right bundle branch block")
    http_graph.add_node("Wide_QRS_Rule", type="Rule", formula="qrs_duration >= 120")
    http_graph.add_edge("Wide_QRS_Rule", "Right_Bundle_Branch_Block", relationship="results_in")
    nx.write_graphml(http_graph, graph_file)
    monkeypatch.setattr("app.config.settings.graph_root", graphs)
    monkeypatch.setattr("app.wiki_service.settings.graph_root", graphs)
    ok = client.get("/api/wiki/diagnosis/Right_Bundle_Branch_Block", params={"graph": "wiki.graphml"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["type"] == "diagnosis"
    assert body["id"] == "Right_Bundle_Branch_Block"
    missing = client.get("/api/wiki/diagnosis/Missing_Dx", params={"graph": "wiki.graphml"})
    assert missing.status_code == 404
    assert missing.json()["detail"] == {"type": "diagnosis", "id": "Missing_Dx"}
