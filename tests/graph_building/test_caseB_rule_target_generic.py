"""Case B / B3: a localization Rule must end in a Diagnosis for its own territory.

Graph slice: tests/fixtures/caseB/kb_build1_localization_slice.graphml (real nx.subgraph of build 1,
run_20261202_110209: `rule_posterolateral_st_elevation` and the LAD vector rules only `results_in`
the shared `acute_myocardial_ischemia_or_infarction` hub). Section titles are the real ones.
"""

from __future__ import annotations

from graph_building.kb_checks import coverage_flags, is_tracked
from graph_building.kb_coverage_checks import TARGET_CHECK
from tests.graph_building.caseB_builder_helpers import A9, ED, build1_sections, load_slice, use_sections

HUB = "acute_myocardial_ischemia_or_infarction"
LOCALIZATION = ["rule_distal_lad_apical_vector", "rule_posterolateral_st_elevation", "rule_very_proximal_lad_vector"]


def _graph():
    graph = load_slice("kb_build1_localization_slice.graphml")
    use_sections(graph, build1_sections())
    return graph


def _flags(graph):
    return [row for row in coverage_flags(graph, [], []) if row["check"] == TARGET_CHECK]


def test_flags_localization_rules_that_only_reach_the_hub():
    graph = _graph()
    rows = _flags(graph)
    assert sorted(row["item"] for row in rows) == LOCALIZATION
    assert "rule_stemi" not in {row["item"] for row in rows}  # generic target is right for a generic rule
    assert all(HUB in row["issue"] for row in rows)
    assert all(is_tracked(row) for row in rows)


def test_section_title_alone_names_the_territory():
    """The rule id says nothing; the cited section's real title does (ED/37 Posterolateral MI)."""
    graph = _graph()
    sections = build1_sections()
    assert "Posterolateral MI" in sections[f"{ED}/37"]["title"]
    graph.G.add_node(
        "rule_pattern_one", type="Rule", Name="Pattern One", formula="a > 0", description="x", sources=[f"{ED}/37"]
    )
    graph.G.add_edge("rule_pattern_one", HUB, relationship="results_in", relation="results_in", sources=[f"{ED}/37"])
    assert "rule_pattern_one" in {row["item"] for row in _flags(graph)}


def test_territory_diagnoses_subtype_of_the_hub_pass():
    graph = _graph()
    territory = {
        "rule_distal_lad_apical_vector": ("distal_lad_occlusion", "Distal LAD Occlusion", f"{ED}/21"),
        "rule_very_proximal_lad_vector": ("proximal_lad_occlusion", "Proximal LAD Occlusion", f"{ED}/21"),
        "rule_posterolateral_st_elevation": ("posterolateral_mi", "Posterolateral MI", f"{ED}/37"),
    }
    for rule, (node, title, section) in territory.items():
        graph.G.add_node(node, type="Diagnosis", Name=title, description=title, sources=[section])
        graph.G.add_edge(node, HUB, relationship="subtype_of", relation="subtype_of", sources=[section])
        graph.G.remove_edge(rule, HUB)
        graph.G.add_edge(rule, node, relationship="results_in", relation="results_in", sources=[section])
    assert _flags(graph) == []
