"""STA-227: GraphML stores list sources as JSON, not Python repr."""

from __future__ import annotations

import io
import json
from pathlib import Path

import networkx as nx
import pytest

from graph_building.graph_saving import load_graphml, save_graphml
from graph_building.paths import BUILTIN_SOURCE_ID
from graph_building.sources import coerce_sources


def test_graphml_sources_saved_as_json(tmp_path: Path):
    graph = nx.DiGraph()
    ids = ["A/V1/11", "A/V1/10"]
    graph.add_node("Node_A", type="Diagnosis", label="A", sources=ids)
    path = tmp_path / "Graph.graphml"
    save_graphml(graph, path)
    loaded = load_graphml(path)
    raw = loaded.nodes["Node_A"]["sources"]
    assert isinstance(raw, str)
    assert json.loads(raw) == ids


def test_graphml_sources_roundtrip_string_stable(tmp_path: Path):
    graph = nx.DiGraph()
    graph.add_node("Node_A", type="Diagnosis", label="A", sources=["A/V1/11", "A/V1/10"])
    first = tmp_path / "once.graphml"
    second = tmp_path / "twice.graphml"
    save_graphml(graph, first)
    loaded = load_graphml(first)
    first_raw = loaded.nodes["Node_A"]["sources"]
    save_graphml(loaded, second)
    again = load_graphml(second)
    assert again.nodes["Node_A"]["sources"] == first_raw


def test_coerce_sources_legacy_repr_and_scalar_ids():
    assert coerce_sources("['A/V1/11', 'A/V1/10']") == ["A/V1/11", "A/V1/10"]
    assert coerce_sources('["A/V1/11", "A/V1/10"]') == ["A/V1/11", "A/V1/10"]
    assert coerce_sources("A/V1/3") == ["A/V1/3"]
    assert coerce_sources("-1") == [BUILTIN_SOURCE_ID]


def test_ecg_feature_dict_round_trips_and_raw_write_raises(tmp_path: Path):
    """nx.write_graphml raises on a dict. The project writer JSON-encodes it and the eval loader restores it."""
    feature = {"name": "ST_deviation_J_point", "lead": "V3"}
    graph = nx.DiGraph()
    graph.add_node(
        "ST_deviation_J_point_lead_V3",
        type="ECG",
        unit="mm",
        ecg_feature=feature,
    )
    with pytest.raises(TypeError, match="GraphML does not support"):
        nx.write_graphml(graph, io.BytesIO())

    path = tmp_path / "Graph.graphml"
    save_graphml(graph, path)
    stored = load_graphml(path).nodes["ST_deviation_J_point_lead_V3"]["ecg_feature"]
    assert isinstance(stored, str)
    assert json.loads(stored) == feature

    from symptom_detection.graph_loading import load_graphml as load_for_rules

    restored = load_for_rules(path).nodes["ST_deviation_J_point_lead_V3"]["ecg_feature"]
    assert restored == feature


def test_coerce_sources_never_uses_eval(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("eval must not be called")

    monkeypatch.setattr("builtins.eval", boom)
    hostile = "__import__('os').system('pwned')"
    assert coerce_sources(hostile) == [hostile]
    assert coerce_sources("['A/V1/11', 'A/V1/10']") == ["A/V1/11", "A/V1/10"]
