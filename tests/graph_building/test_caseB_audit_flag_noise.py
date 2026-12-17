"""Case B / C: the 16 build-1 `number_provenance` flags the lead dismissed in one call.

Slice: tests/fixtures/caseB/kb_build1_zero_flag_slice.graphml, a real nx.subgraph of build 1
(runs/run_20261202_110209): the 16 nodes of the review table (14 ECG vector/pattern nodes with their real
formulas, plus the type 2 and type 3 MI Qualifiers) and the real ST feature nodes they read.
Real checks, real spans from the real sections.
"""

from __future__ import annotations

from graph_building.kb_checks import (
    coverage_flags,
    formula_number_tokens,
    number_provenance_flags,
    provenance_formula_numbers,
    text_numbers,
)
from graph_building.kb_coverage_checks import ZERO_CHECK
from graph_building.sources import coerce_sources
from tests.graph_building.caseB_builder_helpers import build1_sections, load_slice, quote_events

SIXTEEN = 16


def _graph():
    return load_slice("kb_build1_zero_flag_slice.graphml")


def _reviewed(graph):
    """The 16 review-table nodes: every literature-cited node of the slice (the ST feature inputs cite none)."""
    return [
        name
        for name, data in graph.G.nodes(data=True)
        if data.get("type") in {"ECG", "Rule", "Qualifier"}
        and any("/" in sid for sid in coerce_sources(data.get("sources")))
    ]


def _events(graph):
    sections = build1_sections()
    quotes = {}
    for name in _reviewed(graph):
        quotes[name] = [(sid, sections[sid]["text"]) for sid in coerce_sources(graph.G.nodes[name].get("sources"))]
    return quote_events(quotes)


def test_number_provenance_no_longer_flags_the_sixteen_nodes():
    graph = _graph()
    assert len(_reviewed(graph)) == SIXTEEN
    flags, _hints = number_provenance_flags(graph, _events(graph), [])
    assert flags == []


def test_zero_is_a_threshold_off_the_st_features_and_type_numerals_are_names():
    assert provenance_formula_numbers("ST_deviation_J_point_lead_II > 0 and age >= 40") == ["40"]
    assert provenance_formula_numbers("heart_rate > 0") == ["0"]  # not an ST deviation: still needs a source
    assert text_numbers("Type 2 MI definition, type 3 MI and type 4a") == []
    assert text_numbers("troponin above 5 times the URL") == ["5"]
    assert formula_number_tokens("age >= 40") == ["40"]


def test_exact_zero_equality_flags_only_vector_toward_avl_pattern():
    graph = _graph()
    rows = [row for row in coverage_flags(graph, _events(graph), []) if row["check"] == ZERO_CHECK]
    assert [row["item"] for row in rows] == ["vector_toward_avl_pattern"]
    assert "ST_deviation_J_point_lead_II" in rows[0]["issue"]
    assert rows[0]["severity"] == "high"


def test_exact_zero_equality_ignores_booleans_and_inequalities():
    graph = _graph()
    graph.G.add_node("flag_rule", type="Rule", Name="Flag", formula="ST_deviation_J_point_lead_II >= 0", sources=[])
    graph.G.add_node("count_rule", type="Rule", Name="Count", formula="0 != ST_deviation_J_point_lead_III", sources=[])
    graph.G.add_node("tolerance_rule", type="Rule", Name="Tol", formula="abs(ST_deviation_J_point_lead_II) <= 0.1", sources=[])
    rows = [row for row in coverage_flags(graph, [], []) if row["check"] == ZERO_CHECK]
    assert sorted(row["item"] for row in rows) == ["count_rule", "vector_toward_avl_pattern"]
