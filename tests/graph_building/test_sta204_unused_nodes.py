"""STA-204: unused graph nodes reported on finish_section and in lead status."""

from __future__ import annotations

from graph_building.GraphBuilder import GraphBuilder
from graph_building.context_editing import ContextEditingMiddleware
from graph_building.lead_worker import finish_section
from graph_building.section_ledger import load_ledger, start_section
from graph_building.unused_nodes import unused_node_rows
from tests.graph_building.test_lead_worker import SID, _lookup, _record


def _graph_basic() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.G.add_node(
        "dx_outcome",
        type="Diagnosis",
        Name="Outcome",
        description="terminal",
        sources=[SID],
    )
    graph.G.add_node(
        "used_feature",
        type="ECG",
        Name="Used Feature",
        formula="heart_rate > 1",
        description="wired",
        sources=[SID],
    )
    graph.G.add_node(
        "unused_pattern",
        type="ECG",
        Name="Unused Pattern",
        formula="heart_rate > 2",
        description="orphan pattern",
        sources=[SID],
    )
    graph.G.add_node(
        "rule_used",
        type="Rule",
        Name="Rule Used",
        formula="used_feature",
        description="uses feature",
        sources=[SID],
    )
    graph.G.add_edge("used_feature", "rule_used", relationship="triggers", relation="triggers")
    graph.G.add_edge("rule_used", "dx_outcome", relationship="results_in", relation="results_in")
    return graph


def _open_section(tmp_path, section_id: str = SID) -> None:
    lookup = _lookup({section_id: _record(section_id)})
    started = start_section(tmp_path, section_id, ["What criterion does this section state?"], lookup=lookup)
    assert not str(started).startswith("Error"), started


def test_only_unused_pattern_listed_not_diagnosis_or_used_feature(tmp_path):
    graph = _graph_basic()
    lookup = _lookup({SID: _record(SID)})
    _open_section(tmp_path, SID)
    finished = finish_section(
        tmp_path,
        SID,
        ["unused_pattern", "used_feature", "dx_outcome", "rule_used"],
        "Section digest.",
        lookup=lookup,
        graph=graph,
    )
    assert finished.startswith("Finished"), finished
    assert "unused_pattern (ECG)" in finished
    unused_block = finished.split("Unused", 1)[-1]
    assert "dx_outcome" not in unused_block
    assert "used_feature" not in unused_block
    assert unused_node_rows(graph) == [("unused_pattern", "ECG")]

    middleware = ContextEditingMiddleware(
        tmp_path,
        inject_status=True,
        graph=graph,
    )
    state = middleware._state_text()
    assert "unused_pattern" in state
    assert "dx_outcome" not in state.split("Unused", 1)[-1]


def test_wiring_pattern_into_rule_removes_it_from_unused_list(tmp_path):
    graph = _graph_basic()
    graph.G.add_edge("unused_pattern", "rule_used", relationship="triggers", relation="triggers")
    assert unused_node_rows(graph) == []
    lookup = _lookup({SID: _record(SID)})
    _open_section(tmp_path, SID)
    finished = finish_section(
        tmp_path,
        SID,
        ["unused_pattern", "used_feature", "dx_outcome", "rule_used"],
        "Section digest.",
        lookup=lookup,
        graph=graph,
    )
    assert finished.startswith("Finished"), finished
    assert "Unused" not in finished


def test_finish_section_succeeds_when_unused_nodes_exist(tmp_path):
    graph = _graph_basic()
    lookup = _lookup({SID: _record(SID)})
    _open_section(tmp_path, SID)
    finished = finish_section(
        tmp_path,
        SID,
        ["unused_pattern", "rule_used", "dx_outcome"],
        "Section digest.",
        lookup=lookup,
        graph=graph,
    )
    assert finished.startswith("Finished"), finished
    assert "Error:" not in finished


SID_TABLE = "Fourth_Def/V2/43"
SID_CRITERIA = "Fourth_Def/V2/44"


def _qwave_lookup():
    return _lookup(
        {
            SID_TABLE: {
                "text": "table body",
                "source_version": "V2",
                "source_id": "Fourth_Def",
                "section": "Chapter > Table 3 Q waves",
                "table_number": "3",
            },
            SID_CRITERIA: {
                "text": "criteria body",
                "source_version": "V2",
                "source_id": "Fourth_Def",
                "section": "Chapter > Prior MI criteria",
            },
        }
    )


def _qwave_graph() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.G.add_node(
        "pathological_q_wave_duration",
        type="ECG",
        Name="Pathological Q Duration",
        formula="QRS_duration > 40",
        description="table criterion",
        sources=[SID_TABLE],
    )
    graph.G.add_node(
        "rule_prior_myocardial_infarction",
        type="Rule",
        Name="Rule Prior MI",
        formula="heart_rate > 0",
        description="criteria rule",
        sources=[SID_CRITERIA],
    )
    graph.G.add_node(
        "prior_mi",
        type="Diagnosis",
        Name="Prior MI",
        description="dx",
        sources=[SID_CRITERIA],
    )
    graph.G.add_edge(
        "rule_prior_myocardial_infarction",
        "prior_mi",
        relationship="results_in",
        relation="results_in",
    )
    return graph


def test_qwave_candidate_rule_and_no_removal_while_related_rule_exists(tmp_path):
    graph = _qwave_graph()
    lookup = _qwave_lookup()
    _open_section(tmp_path, SID_TABLE)
    table_done = finish_section(
        tmp_path,
        SID_TABLE,
        ["pathological_q_wave_duration"],
        "Table 3 encoded.",
        lookup=lookup,
        graph=graph,
    )
    assert "pathological_q_wave_duration (ECG)" in table_done
    assert "delete_node" not in table_done

    _open_section(tmp_path, SID_CRITERIA)
    criteria_done = finish_section(
        tmp_path,
        SID_CRITERIA,
        ["rule_prior_myocardial_infarction", "prior_mi"],
        "Criteria encoded.",
        lookup=lookup,
        graph=graph,
    )
    assert criteria_done.startswith("Finished"), criteria_done

    ledger = load_ledger(tmp_path)
    assert ledger["sections"][SID_TABLE]["status"] == "done"
    assert ledger["sections"][SID_CRITERIA]["status"] == "done"

    status_middleware = ContextEditingMiddleware(
        tmp_path,
        inject_status=True,
        graph=graph,
    )
    status = status_middleware._state_text()
    assert "pathological_q_wave_duration" in status
    assert "rule_prior_myocardial_infarction" in status
    assert "delete_node" not in status


def test_removal_hint_only_after_all_sections_and_no_candidate(tmp_path):
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    orphan_sid = "book/v9/5"
    graph.G.add_node(
        "lonely_pattern",
        type="ECG",
        Name="Lonely",
        formula="heart_rate > 9",
        description="no related rule",
        sources=[orphan_sid],
    )
    lookup = _lookup({orphan_sid: _record(orphan_sid)})
    _open_section(tmp_path, orphan_sid)
    finished = finish_section(
        tmp_path,
        orphan_sid,
        ["lonely_pattern"],
        "Done.",
        lookup=lookup,
        graph=graph,
    )
    assert "delete_node" in finished
    assert "Rules that may need this node" not in finished


def test_table_finishes_before_consumer_section_shows_open_count_not_removal(tmp_path):
    graph = _qwave_graph()
    lookup = _qwave_lookup()
    _open_section(tmp_path, SID_TABLE)
    _open_section(tmp_path, SID_CRITERIA)
    table_done = finish_section(
        tmp_path,
        SID_TABLE,
        ["pathological_q_wave_duration"],
        "Table 3 encoded.",
        lookup=lookup,
        graph=graph,
    )
    assert "Unused so far" in table_done
    assert "still open" in table_done
    assert "delete_node" not in table_done

    graph.G.add_edge(
        "pathological_q_wave_duration",
        "rule_prior_myocardial_infarction",
        relationship="triggers",
        relation="triggers",
    )
    graph.G.nodes["rule_prior_myocardial_infarction"]["formula"] = (
        "pathological_q_wave_duration and heart_rate > 0"
    )
    assert unused_node_rows(graph) == []
