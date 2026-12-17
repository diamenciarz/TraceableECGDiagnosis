"""Case B / B1: a Qualifier that defines a condition, with no Diagnosis tree, is flagged.

Graph slice: tests/fixtures/caseB/kb_build1_condition_slice.graphml (real nx.subgraph of build 1,
run_20261202_110209, see PROVENANCE.md). Source text and titles are the real sections. Real checks, real
resolve_flags, real node history.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graph_building.kb_checks import (
    CONDITION_CHECK,
    DISMISS_OUTCOMES,
    collect_check_rows,
    coverage_flags,
    is_tracked,
    open_tracked_ids,
    resolve_flags,
)
from graph_building.node_history import NodeHistoryLog
from graph_building.run_state import AUDIT_FLAGS_STORE, RunState, discard_run_state
from graph_building.sources import coerce_sources
from tests.graph_building.caseB_builder_helpers import (
    build1_sections,
    load_slice,
    quote_events,
    record_quote,
    section_lookup,
    use_sections,
)

CONDITIONS = [
    "type1_mi_definition_context",
    "type2_mi_definition_context",
    "type3_mi_definition_context",
    "type4a_mi_definition_context",
    "type5_mi_definition_context",
    "reinfarction_context",
    "prior_mi_definition_context",
    "takotsubo_ecg_context",
]


def _graph():
    graph = load_slice("kb_build1_condition_slice.graphml")
    use_sections(graph, build1_sections())
    return graph


def _events(graph: Any) -> list[dict[str, Any]]:
    sections = build1_sections()
    quotes = {}
    for name in CONDITIONS + ["acs_stemi_nstemi_context"]:
        sources = coerce_sources(graph.G.nodes[name].get("sources"))
        quotes[name] = [(sid, sections[sid]["text"]) for sid in sources]
    return quote_events(quotes)


def _flagged(graph: Any) -> list[str]:
    return sorted(
        row["item"] for row in coverage_flags(graph, _events(graph), []) if row["check"] == CONDITION_CHECK
    )


def test_flags_every_condition_qualifier_without_a_diagnosis():
    graph = _graph()
    assert _flagged(graph) == sorted(CONDITIONS)
    rows = [row for row in coverage_flags(graph, _events(graph), []) if row["check"] == CONDITION_CHECK]
    assert {row["severity"] for row in rows} == {"high"}
    assert all(is_tracked(row) for row in rows)


def test_a_diagnosis_citing_the_same_sections_clears_every_flag():
    graph = _graph()
    for name in CONDITIONS:
        sources = coerce_sources(graph.G.nodes[name].get("sources"))
        graph.G.add_node(
            name.replace("_context", "").replace("_definition", "_dx"),
            type="Diagnosis",
            Name=name,
            description="Diagnosis for the condition.",
            sources=sources,
        )
    assert _flagged(graph) == []


def test_not_a_diagnosis_needs_a_quote_and_false_flag_without_quote_is_refused(tmp_path: Path):
    graph = _graph()
    sections = build1_sections()
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    history.bind_sections(section_lookup(sections))
    node = "takotsubo_ecg_context"
    section_id = coerce_sources(graph.G.nodes[node].get("sources"))[0]
    text = sections[section_id]["text"]
    record_quote(history, node, section_id, text, text, sections[section_id]["title"])
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)

    rows, _hints = collect_check_rows(graph, tmp_path)
    row = next(r for r in rows if r["check"] == CONDITION_CHECK and r["item"] == node)
    assert "not_a_diagnosis" in DISMISS_OUTCOMES
    assert row["flag_id"] in open_tracked_ids(graph, tmp_path)

    quoted = text[40:120]
    assert len(quoted) >= 20 and quoted in text
    outcome = resolve_flags(
        graph,
        tmp_path,
        [
            {"flag_id": row["flag_id"], "outcome": "not_a_diagnosis", "reason": "The lead judged it not a diagnosis."},
            {"flag_id": row["flag_id"], "outcome": "false_flag", "reason": "short quote " + quoted[:10]},
            {"flag_id": row["flag_id"], "outcome": "overruled", "reason": quoted},
        ],
    )
    assert [item["ok"] for item in outcome["results"]] == [False, False, False]
    assert "quotes at least 20 characters" in outcome["results"][0]["error"]
    assert "does not accept outcome overruled" in outcome["results"][2]["error"]
    assert row["flag_id"] in outcome["open"]

    accepted = resolve_flags(
        graph,
        tmp_path,
        [{"flag_id": row["flag_id"], "outcome": "not_a_diagnosis", "reason": f"The source says: {quoted}"}],
    )
    assert accepted["results"][0] == {"flag_id": row["flag_id"], "ok": True, "outcome": "not_a_diagnosis"}
    assert row["flag_id"] not in accepted["open"]
    discard_run_state(tmp_path)


def test_not_a_diagnosis_is_only_for_condition_without_tree(tmp_path: Path):
    graph = _graph()
    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)
    graph.G.nodes["stemi"]["sources"] = []
    rows, _hints = collect_check_rows(graph, tmp_path)
    other = next(r for r in rows if r["check"] != CONDITION_CHECK and r.get("flag_id"))
    result = resolve_flags(
        graph, tmp_path, [{"flag_id": other["flag_id"], "outcome": "not_a_diagnosis", "reason": "x" * 40}]
    )
    assert result["results"][0]["ok"] is False
    assert "does not accept outcome not_a_diagnosis" in result["results"][0]["error"]
    discard_run_state(tmp_path)
