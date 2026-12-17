"""Caps and ordering of ``overlap_for_text`` on small synthetic graphs. No network."""

from __future__ import annotations

import networkx as nx

from graph_building.content_overlap import (
    MAX_CANDIDATES,
    MAX_PER_REASON,
    REASON_EXACT,
    REASON_INPUTS,
    REASON_SECTION,
    REASON_WORDING,
    overlap_for_text,
)
from graph_building.section_structure import SectionStructure

QUERY = "Elevation of the ST segment of at least 2 mm in V2"


def _graph(nodes: dict[str, dict]) -> nx.Graph:
    graph = nx.DiGraph()
    for name, data in nodes.items():
        graph.add_node(name, **data)
    return graph


def _reasons(report) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for row in report.candidates:
        out.setdefault(row.reason, []).append(row.node_id)
    return out


def test_top_wording_match_keeps_a_slot_when_other_reasons_fill_the_list():
    nodes: dict[str, dict] = {}
    for i in range(MAX_PER_REASON):
        nodes[f"exact_{i}"] = {"type": "Qualifier", "text": "ST elevation of 2 mm in V2"}
        nodes[f"inputs_{i}"] = {"type": "Qualifier", "text": "ST elevation of 3 mm in V2"}
    nodes["wording_hit"] = {"type": "Qualifier", "text": "Elevation of the ST segment"}
    report = overlap_for_text(_graph(nodes), QUERY)
    by_reason = _reasons(report)
    assert len(by_reason[REASON_EXACT]) == MAX_PER_REASON
    assert len(by_reason[REASON_INPUTS]) == MAX_PER_REASON - 1
    assert by_reason[REASON_WORDING] == ["wording_hit"]
    assert len(report.candidates) == MAX_CANDIDATES


def test_94_tied_seed_nodes_are_cut_by_node_id():
    nodes = {
        f"seed_ecg_{i:02d}": {"type": "ECG", "text": "Elevation of the ST segment"}
        for i in reversed(range(94))
    }
    report = overlap_for_text(_graph(nodes), QUERY)
    assert [row.node_id for row in report.candidates] == [
        f"seed_ecg_{i:02d}" for i in range(MAX_PER_REASON)
    ]
    assert {row.reason for row in report.candidates} == {REASON_WORDING}


def test_related_section_is_capped():
    def _section(index: int) -> SectionStructure:
        return SectionStructure(
            section_id=f"Book/V1/{index}",
            heading_path="",
            prev_section_id="",
            next_section_id="",
            table_number="",
            figure_number="",
            is_box=False,
            file_name="Book",
            version="V1",
            index=index,
        )

    nodes = {
        f"neighbour_{i}": {"type": "Qualifier", "text": f"unrelated words {i}", "sources": "Book/V1/2"}
        for i in range(8)
    }
    index = {"Book/V1/1": _section(1), "Book/V1/2": _section(2)}
    report = overlap_for_text(
        _graph(nodes), "nothing alike here", section_id="Book/V1/1", section_index=index
    )
    ids = [row.node_id for row in report.candidates]
    assert {row.reason for row in report.candidates} == {REASON_SECTION}
    assert ids == [f"neighbour_{i}" for i in range(MAX_PER_REASON)]
