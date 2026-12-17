"""Source Viewer scope: only the sources/editions the loaded graph was built from."""

import json
from pathlib import Path

import networkx as nx
import pytest
from fastapi import HTTPException

from app.book_service import get_book_payload
from app.graph_sources import graph_sources, sources_for_graph_file


@pytest.fixture(autouse=True)
def _isolate_preferred_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.literature.load_preferred_versions", lambda path=None: {})


def _write_jsonl(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"page_content": text, "metadata": {"index": 0, "title": "Intro", "heading_level": 1}}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def _corpus(root: Path) -> Path:
    docs = root / "literature"
    _write_jsonl(docs / "BookA" / "generated_documents" / "V1" / "book_documents.jsonl", "A v1")
    _write_jsonl(docs / "BookA" / "generated_documents" / "V2" / "book_documents.jsonl", "A v2")
    _write_jsonl(docs / "BookB" / "generated_documents" / "V1" / "book_documents.jsonl", "B v1")
    _write_jsonl(docs / "Unused" / "generated_documents" / "V1" / "book_documents.jsonl", "unused")
    return docs


def _graph(path: Path, node_sources: dict[str, list] | None = None, edge_sources: list | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    graph = nx.DiGraph()
    for node, sources in (node_sources or {}).items():
        graph.add_node(node, type="Rule", sources=str(sources))
    if edge_sources is not None:
        graph.add_node("x", sources="[-1]")
        graph.add_node("y", sources="[-1]")
        graph.add_edge("x", "y", sources=str(edge_sources))
    nx.write_graphml(graph, path)


def _selection(folder: Path, files: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "source_selection.json").write_text(json.dumps({"files": files}), encoding="utf-8")


def _book(docs: Path, runs: Path, path: str | None, scope: str = "graph"):
    return get_book_payload(docs, "book_documents.jsonl", runs, None, graph_relative_path=path, scope=scope)


def test_selection_limits_sources_and_versions(tmp_path: Path):
    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"
    run = runs / "run_a"
    _graph(run / "Graph.graphml", {"r1": ["BookA/V2/0"]})
    _selection(run, [{"name": "BookA", "version": "V2"}, {"name": "BookB", "version": "V1"}])

    used = sources_for_graph_file(run / "Graph.graphml", runs)
    assert used.pairs() == [("BookA", "V2"), ("BookB", "V1")]
    assert used.basis == ["selection", "graph_citations"]

    payload = _book(docs, runs, "run_a/Graph.graphml")
    assert payload.graph_loaded is True
    assert [(d.file_name, d.version, d.versions) for d in payload.documents] == [
        ("BookA", "V2", ["V2"]),
        ("BookB", "V1", ["V1"]),
    ]
    assert set(payload.documents[0].sections_by_version) == {"V2"}
    assert payload.documents[0].sections[0].page_content == "A v2"
    assert {s.metadata.source_id for s in payload.sections} == {"BookA/V2/0", "BookB/V1/0"}
    assert payload.missing_sources == []


def test_fork_includes_inherited_citation_edition(tmp_path: Path):
    """A fork moved BookA to V2 but inherited nodes still cite V1: show both."""
    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"
    run = runs / "run_fork"
    _graph(run / "Graph.graphml", {"old": ["BookA/V1/0"], "new": ["BookA/V2/0"]}, edge_sources=["BookB/V1/0"])
    _selection(run, [{"name": "BookA", "version": "V2"}])

    used = sources_for_graph_file(run / "Graph.graphml", runs)
    assert used.pairs() == [("BookA", "V1"), ("BookA", "V2"), ("BookB", "V1")]
    by_name = used.by_name()
    assert by_name["BookA"].primary_version == "V2"
    assert by_name["BookB"].primary_version == "V1"

    payload = _book(docs, runs, "run_fork/Graph.graphml")
    book_a = payload.documents[0]
    assert book_a.version == "V2"
    assert book_a.versions == ["V1", "V2"]
    assert [d.file_name for d in payload.documents] == ["BookA", "BookB"]


def test_catalog_used_when_selection_missing(tmp_path: Path):
    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"
    run = runs / "run_cat"
    _graph(run / "Graph.graphml")
    (run / "source_catalog.json").write_text(
        json.dumps({"files": [{"name": "BookA", "latest_version": "V1", "versions": ["V1", "V2"]}]}),
        encoding="utf-8",
    )
    used = sources_for_graph_file(run / "Graph.graphml", runs)
    assert used.pairs() == [("BookA", "V1")]
    assert used.basis == ["catalog"]


def test_checkpoint_prefers_own_folder_then_run(tmp_path: Path):
    runs = tmp_path / "runs"
    run = runs / "run_cp"
    checkpoint = run / "checkpoints" / "0001_x"
    _graph(run / "Graph.graphml")
    _graph(checkpoint / "Graph.graphml")
    _selection(run, [{"name": "BookB", "version": "V1"}])
    assert sources_for_graph_file(checkpoint / "Graph.graphml", runs).pairs() == [("BookB", "V1")]
    (checkpoint / "source_catalog.json").write_text(
        json.dumps({"files": [{"name": "BookA", "latest_version": "V1"}]}), encoding="utf-8"
    )
    # Selection (run) wins over catalog (checkpoint): selection is what the operator chose.
    assert sources_for_graph_file(checkpoint / "Graph.graphml", runs).pairs() == [("BookB", "V1")]


def test_legacy_graph_falls_back_to_node_history(tmp_path: Path):
    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"
    run = runs / "run_old"
    run.mkdir(parents=True)
    (run / "Graph.graphml").write_text("<graphml/>", encoding="utf-8")
    (run / "node_history.json").write_text(
        json.dumps({"events": [{"node": "n", "sources": ["BookB/V1/0", "-1"]}]}), encoding="utf-8"
    )
    used = sources_for_graph_file(run / "Graph.graphml", runs)
    assert used.pairs() == [("BookB", "V1")]
    assert used.basis == ["node_history"]
    assert [d.file_name for d in _book(docs, runs, "run_old/Graph.graphml").documents] == ["BookB"]


def test_graph_without_any_source_record_is_empty(tmp_path: Path):
    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"
    _graph(runs / "run_bare" / "Graph.graphml", {"ecg": [-1]})
    payload = _book(docs, runs, "run_bare/Graph.graphml")
    assert payload.graph_loaded is True
    assert payload.documents == []
    assert payload.graph_sources == []


def test_missing_edition_reported(tmp_path: Path):
    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"
    run = runs / "run_gone"
    _graph(run / "Graph.graphml", {"r": ["BookA/V9/0", "Deleted/V1/3"]})
    payload = _book(docs, runs, "run_gone/Graph.graphml")
    assert payload.documents == []
    assert sorted(payload.missing_sources) == ["BookA/V9", "Deleted/V1"]


def test_no_graph_loaded_returns_empty_state(tmp_path: Path):
    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    for path in (None, "", "nope/Graph.graphml"):
        payload = _book(docs, runs, path)
        assert payload.scope == "graph"
        assert payload.graph_loaded is False
        assert payload.documents == [] and payload.sections == []


def test_all_scope_unchanged(tmp_path: Path):
    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"
    payload = _book(docs, runs, None, scope="all")
    assert [d.file_name for d in payload.documents] == ["BookA", "BookB", "Unused"]
    assert payload.documents[0].versions == ["V1", "V2"]
    assert payload.graph_loaded is None


def test_headless_graph_sources_validates_path(tmp_path: Path):
    runs = tmp_path / "runs"
    run = runs / "run_h"
    _graph(run / "Graph.graphml", {"r": ["BookB/V1/0"]})
    result = graph_sources("run_h/Graph.graphml", runs, tmp_path / "nowhere").to_json()
    assert result["graph_path"] == "run_h/Graph.graphml"
    assert result["basis"] == ["graph_citations"]
    assert result["ancestry"] == [{"run": "run_h", "graph_path": "run_h/Graph.graphml", "found_via": "loaded"}]
    (source,) = result["sources"]
    assert (source["name"], source["versions"], source["main_version"]) == ("BookB", ["V1"], "V1")
    (detail,) = source["version_details"]
    assert detail["node_count"] == 1 and detail["is_main"] is True
    assert detail["available"] is False  # not under the given documents root
    assert detail["origin_run"] == "run_h" and detail["status"] == "cited"
    with pytest.raises(HTTPException):
        graph_sources("../escape/Graph.graphml", runs)


def test_api_book_defaults_to_graph_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    from app import main

    docs = _corpus(tmp_path)
    runs = tmp_path / "runs"
    run = runs / "run_api"
    _graph(run / "Graph.graphml", {"r": ["BookB/V1/0"]})
    monkeypatch.setattr(type(main.settings), "documents_root_resolved", property(lambda self: docs))
    monkeypatch.setattr(type(main.settings), "graph_root_resolved", property(lambda self: runs))
    client = TestClient(main.app)

    body = client.get("/api/book", params={"path": "run_api/Graph.graphml"}).json()
    assert [d["file_name"] for d in body["documents"]] == ["BookB"]
    assert body["graph_loaded"] is True

    empty = client.get("/api/book").json()
    assert empty["graph_loaded"] is False and empty["documents"] == []

    everything = client.get("/api/book", params={"scope": "all"}).json()
    assert [d["file_name"] for d in everything["documents"]] == ["BookA", "BookB", "Unused"]

    sources = client.get("/api/graph/sources", params={"path": "run_api/Graph.graphml"}).json()
    assert [(s["name"], s["versions"], s["main_version"]) for s in sources["sources"]] == [("BookB", ["V1"], "V1")]
    assert sources["sources"][0]["version_details"][0]["available"] is True
