"""STA-227: wiki source chips use coerce_sources for GraphML list attributes."""

from __future__ import annotations

import networkx as nx

from graph_building.paths import BUILTIN_SOURCE_ID
from reasoning.wiki_index import build_wiki_index
from reasoning.wiki_pages import build_page
from tests.reasoning.test_read_tools import _case


def _source_link_ids(page: dict) -> list[str]:
    blocks = page.get("blocks") or []
    for block in blocks:
        if block.get("kind") == "links" and block.get("relation") == "source":
            return [str(item.get("id") or "") for item in block.get("items") or []]
    return []


def test_wiki_page_source_links_after_graphml_save_load(tmp_path):
    from graph_building.graph_saving import load_graphml, save_graphml

    graph = nx.DiGraph()
    graph.add_node(
        "Dx_A",
        type="Diagnosis",
        label="A",
        sources=["A/V1/11", "A/V1/10"],
    )
    path = tmp_path / "Graph.graphml"
    save_graphml(graph, path)
    loaded = load_graphml(path)
    page = build_page("diagnosis", "Dx_A", graph=loaded, case=_case())
    assert _source_link_ids(page) == ["A/V1/11", "A/V1/10"]


def test_wiki_page_source_links_from_json_graphml_sources():
    graph = nx.DiGraph()
    graph.add_node(
        "Dx_A",
        type="Diagnosis",
        label="A",
        sources='["A/V1/11", "A/V1/10"]',
    )
    page = build_page("diagnosis", "Dx_A", graph=graph, case=_case())
    assert _source_link_ids(page) == ["A/V1/11", "A/V1/10"]


def test_wiki_page_source_links_from_legacy_repr():
    graph = nx.DiGraph()
    graph.add_node(
        "Dx_A",
        type="Diagnosis",
        label="A",
        sources="['A/V1/11', 'A/V1/10']",
    )
    page = build_page("diagnosis", "Dx_A", graph=graph, case=_case())
    assert _source_link_ids(page) == ["A/V1/11", "A/V1/10"]


def test_wiki_index_source_rows_have_clean_ids():
    graph = nx.DiGraph()
    graph.add_node(
        "Dx_A",
        type="Diagnosis",
        label="A",
        sources="['A/V1/11', 'A/V1/10']",
    )
    rows = build_wiki_index(graph)
    source_rows = [row for row in rows if row.get("type") == "source"]
    ids = {row["id"] for row in source_rows}
    assert ids == {"A/V1/11", "A/V1/10"}
    for row in source_rows:
        assert "[" not in row["id"]
        assert "'" not in row["id"]


def test_wiki_page_single_source_and_builtin():
    graph = nx.DiGraph()
    graph.add_node("Dx_one", type="Diagnosis", label="one", sources="A/V1/3")
    page_one = build_page("diagnosis", "Dx_one", graph=graph, case=_case())
    assert _source_link_ids(page_one) == ["A/V1/3"]

    graph.add_node("Feat_builtin", type="ECG", label="builtin", sources="-1")
    page_builtin = build_page("feature", "Feat_builtin", graph=graph, case=_case())
    assert _source_link_ids(page_builtin) == [BUILTIN_SOURCE_ID]
