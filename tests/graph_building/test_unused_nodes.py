"""Unused-node detection and hint wording (STA-192).

A node is unused when it is literature-backed, not a Diagnosis, not named in
another node's formula, and has no outgoing canonical relationship. Hints
name candidate rules from related sections, or else propose_tree / merge /
delete depending on whether later sections remain.
"""

from __future__ import annotations

from graph_building.GraphBuilder import GraphBuilder
from graph_building.paths import BUILTIN_SOURCE_ID
from graph_building.unused_nodes import (
    all_sections_closed,
    candidate_rules_for_node,
    format_finish_section_unused_block,
    format_node_hint,
    format_status_unused_line,
    node_is_consumed,
    open_section_count,
    unused_node_rows,
    unused_nodes_for_section,
)

LIT = "Book/V1/1"


def _graph() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    return graph


def test_diagnosis_and_formula_input_and_canonical_edge_are_consumed():
    graph = _graph()
    graph.G.add_node("dx", type="Diagnosis", sources=[LIT])
    graph.G.add_node("used", type="ECG", formula="heart_rate > 1", sources=[LIT])
    graph.G.add_node("orphan", type="ECG", formula="heart_rate > 2", sources=[LIT])
    graph.G.add_node("rule", type="Rule", formula="used", sources=[LIT])
    graph.G.add_node("hr", type="ECG", formula="heart_rate > 0", sources=[LIT])
    graph.G.add_node("uses_hr", type="Rule", formula="hr > 0", sources=[LIT])
    graph.G.add_edge("used", "rule", relationship="triggers", relation="triggers")
    graph.G.add_edge("rule", "dx", relationship="results_in", relation="results_in")
    graph.G.add_edge("uses_hr", "dx", relationship="results_in", relation="results_in")
    assert node_is_consumed(graph, "dx") is True
    assert node_is_consumed(graph, "used") is True
    assert node_is_consumed(graph, "rule") is True
    assert node_is_consumed(graph, "hr") is True
    assert node_is_consumed(graph, "orphan") is False
    assert node_is_consumed(graph, "missing") is True
    assert unused_node_rows(graph) == [("orphan", "ECG")]
    assert unused_node_rows(None) == []


def test_builtin_only_nodes_are_not_unused_and_noncanonical_edge_does_not_consume():
    graph = _graph()
    graph.G.add_node("hr", type="ECG", sources=[BUILTIN_SOURCE_ID])
    graph.G.add_node("mentioned", type="ECG", sources=[LIT])
    graph.G.add_node("other", type="ECG", sources=[LIT])
    graph.G.add_edge("mentioned", "other", relationship="see_also", relation="see_also")
    assert unused_node_rows(graph) == [("mentioned", "ECG"), ("other", "ECG")]
    assert "hr" not in {name for name, _type in unused_node_rows(graph)}


def test_open_section_count_counts_pending_and_in_progress_only():
    ledger = {
        "sections": {
            "a": {"status": "pending"},
            "b": {"status": "in_progress"},
            "c": {"status": "done"},
            "d": {"status": "failed"},
            "e": "not-a-dict",
        }
    }
    assert open_section_count(ledger) == 2
    assert all_sections_closed(ledger) is False
    assert open_section_count({}) == 0
    assert all_sections_closed({"sections": {"a": {"status": "done"}}}) is True
    assert all_sections_closed({"sections": {}}) is True


def test_hint_wording_depends_on_candidate_rules_and_whether_sections_remain():
    with_rules = format_node_hint("q_wave", candidate_rules=["prior_mi_rule"], all_sections_done=False)
    assert with_rules.startswith("Rules that may need this node: prior_mi_rule.")
    assert "propose_tree" in with_rules
    assert "merge_nodes" in with_rules
    assert "A later section may still use it." in with_rules
    assert "delete_node" not in with_rules
    done_with_rules = format_node_hint("q_wave", candidate_rules=["prior_mi_rule"], all_sections_done=True)
    assert "A later section may still use it." not in done_with_rules
    assert "delete_node" not in done_with_rules
    later = format_node_hint("q_wave", candidate_rules=[], all_sections_done=False)
    assert later.startswith("Wire it into a rule with propose_tree")
    assert "A later section may still use it." in later
    assert "delete_node" not in later
    done = format_node_hint("q_wave", candidate_rules=[], all_sections_done=True)
    assert "delete_node" in done
    assert "A later section may still use it." not in done


def test_unused_for_section_keeps_listed_ids_or_nodes_sourced_from_that_section():
    graph = _graph()
    graph.G.add_node("listed", type="ECG", sources=["Book/V1/9"])
    graph.G.add_node("same_section", type="ECG", sources=[LIT])
    graph.G.add_node("other_section", type="ECG", sources=["Book/V1/2"])
    rows = unused_nodes_for_section(graph, LIT, ["listed"])
    names = {name for name, _type in rows}
    assert names == {"listed", "same_section"}
    assert "other_section" not in names
    assert unused_nodes_for_section(None, LIT, ["listed"]) == []


def test_finish_block_and_status_line_pluralize_open_sections():
    graph = _graph()
    graph.G.add_node("orphan", type="ECG", sources=[LIT])
    one = format_finish_section_unused_block(
        graph,
        LIT,
        ["orphan"],
        open_sections=1,
        all_sections_done=False,
    )
    assert one.startswith("Unused so far, 1 section still open:")
    assert "orphan (ECG):" in one
    assert "A later section may still use it." in one
    many = format_status_unused_line(graph, open_sections=3, all_sections_done=False)
    assert many.startswith("Unused so far (1), 3 sections still open: orphan.")
    finished = format_status_unused_line(graph, open_sections=0, all_sections_done=True)
    assert finished.startswith("Unused nodes (1): orphan.")
    assert "delete_node" in finished
    # Empty node_ids still includes unused nodes sourced from this section.
    empty_ids = format_finish_section_unused_block(
        graph, LIT, [], open_sections=0, all_sections_done=True
    )
    assert empty_ids.startswith("Unused nodes after all sections finished:")
    assert "orphan (ECG):" in empty_ids
    other = format_finish_section_unused_block(
        graph, "Book/V1/9", [], open_sections=0, all_sections_done=True
    )
    assert other == ""


def test_candidate_rules_are_rules_sourced_from_related_sections():
    graph = _graph()
    graph.G.add_node("q_wave", type="ECG", sources=["Book/V1/10"])
    graph.G.add_node("prior_mi_rule", type="Rule", formula="heart_rate > 0", sources=["Book/V1/11"])
    graph.G.add_node("unrelated_rule", type="Rule", formula="heart_rate > 0", sources=["Other/V1/0"])
    from graph_building.section_structure import SectionStructure

    index = {
        "Book/V1/10": SectionStructure(
            section_id="Book/V1/10",
            heading_path="Chapter > Table 3",
            prev_section_id="",
            next_section_id="Book/V1/11",
            table_number="3",
            figure_number="",
            is_box=False,
            file_name="Book",
            version="V1",
            index=10,
        ),
        "Book/V1/11": SectionStructure(
            section_id="Book/V1/11",
            heading_path="Chapter > Criteria",
            prev_section_id="Book/V1/10",
            next_section_id="",
            table_number="",
            figure_number="",
            is_box=False,
            file_name="Book",
            version="V1",
            index=11,
        ),
    }
    rules = candidate_rules_for_node(
        graph,
        "q_wave",
        section_id="Book/V1/10",
        section_index=index,
    )
    assert rules == ["prior_mi_rule"]
