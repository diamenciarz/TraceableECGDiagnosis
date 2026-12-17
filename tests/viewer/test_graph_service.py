import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from app.graph_service import load_and_normalize_graph, validate_graph_path
from graph_building.run_state import NODE_HISTORY_STORE, RunState, discard_run_state, persist_run, replace_store


def test_validate_graph_path_accepts_relative_graphml(tmp_path: Path):
    root = tmp_path / "graphs"
    root.mkdir()
    graph_path = root / "a.graphml"
    graph_path.write_text("<graphml/>", encoding="utf-8")

    resolved = validate_graph_path("a.graphml", root)
    assert resolved == graph_path.resolve()


def test_validate_graph_path_rejects_escape(tmp_path: Path):
    root = tmp_path / "graphs"
    root.mkdir()

    with pytest.raises(HTTPException) as exc:
        validate_graph_path("../outside.graphml", root)

    assert exc.value.status_code == 400


def test_validate_graph_path_rejects_non_graphml(tmp_path: Path):
    root = tmp_path / "graphs"
    root.mkdir()
    bad = root / "a.txt"
    bad.write_text("hello", encoding="utf-8")

    with pytest.raises(HTTPException) as exc:
        validate_graph_path("a.txt", root)

    assert exc.value.status_code == 400


def test_normalization_builds_source_mappings():
    fixture = Path(__file__).parent / "data" / "sample.graphml"
    normalized = load_and_normalize_graph(fixture, "sample.graphml")

    assert normalized.meta.node_count == 2
    assert normalized.meta.edge_count == 1
    assert "2" in normalized.source_to_nodes
    assert len(normalized.source_to_nodes["2"]) == 2
    assert "2" in normalized.source_to_edges
    assert len(normalized.source_to_edges["2"]) == 1

    edge = normalized.edges[0]
    assert edge.relation == "SUGGESTS"
    assert edge.number == 4
    assert normalized.node_history == []


def test_load_graph_reads_sibling_node_history(tmp_path: Path):
    graph_path = tmp_path / "Graph.graphml"
    graph_path.write_text(
        (Path(__file__).parent / "data" / "sample.graphml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    RunState.load(tmp_path)
    replace_store(
        tmp_path,
        NODE_HISTORY_STORE,
        {
            "schema_version": 2,
            "events": [
                {
                    "event_id": "e1",
                    "op": "created",
                    "node": "Rule_1",
                    "tool": "apply_findings",
                    "thoughts": "Created the rule.",
                    "quotes": [{
                        "text": "snippet",
                        "source_id": "Book",
                        "source_version": "1",
                        "section_id": "2",
                        "section": "Synthetic",
                        "start": 0,
                        "end": 7,
                        "span_kind": "verbatim",
                    }],
                    "sources": ["2"],
                }
            ],
        },
    )
    persist_run(tmp_path)
    discard_run_state(tmp_path)
    normalized = load_and_normalize_graph(graph_path, "Graph.graphml")
    assert len(normalized.node_history) == 1
    assert normalized.node_history[0].node == "Rule_1"
    assert normalized.node_history[0].quotes[0]["text"] == "snippet"
    assert normalized.node_history[0].quotes[0]["section_id"] == "2"
    assert normalized.node_history[0].quotes[0]["span_kind"] == "verbatim"


def test_graph_label_prefers_name_attribute(tmp_path: Path):
    graph_path = tmp_path / "Graph.graphml"
    graph_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="n_label" for="node" attr.name="label" attr.type="string"/>
  <key id="n_name" for="node" attr.name="Name" attr.type="string"/>
  <key id="n_type" for="node" attr.name="type" attr.type="string"/>
  <graph edgedefault="directed">
    <node id="rca_occlusion">
      <data key="n_label">rca_occlusion</data>
      <data key="n_name">RCA Occlusion</data>
      <data key="n_type">Diagnosis</data>
    </node>
  </graph>
</graphml>
""",
        encoding="utf-8",
    )
    normalized = load_and_normalize_graph(graph_path, "Graph.graphml")
    assert normalized.nodes[0].id == "rca_occlusion"
    assert normalized.nodes[0].label == "RCA Occlusion"
    assert "Name" not in normalized.nodes[0].attrs
    assert "label" not in normalized.nodes[0].attrs
