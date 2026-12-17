"""Atomic propose_tree draft+commit and show_subtree."""

import json
import threading
from pathlib import Path

from langchain_core.messages import HumanMessage

from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord
from graph_building.tools import get_graph_analysis_tools
from run_records.provenance import load_provenance

S1 = "Book/V2/0"
QUOTE = "ST elevation in lead III exceeds lead II."
III = "ST_deviation_J_point_lead_III"
II = "ST_deviation_J_point_lead_II"
V2 = "ST_deviation_J_point_lead_V2"


def _tool(tools, name):
    return next(item for item in tools if getattr(item, "name", None) == name)


def _span(text=QUOTE, section_id=S1, body=QUOTE):
    start = body.find(text)
    assert start >= 0, text
    return {
        "section_id": section_id,
        "source_id": "Book",
        "source_version": "2",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }


def _cite():
    return {
        "thoughts": "The section states this criterion.",
        "quote": _span(),
    }


def _bind(graph, body: str) -> None:
    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=body, source_version="2")

    graph.set_section_record_lookup(lookup)


def _builder():
    graph = GraphBuilder()
    _bind(graph, QUOTE)
    graph.set_persist_quotes(False)
    return graph


def _bound(graph, tmp_path: Path):
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    tools = {item.name: item for item in get_history_graph_tools(graph, history, tmp_path)}
    return tools["propose_tree"], tools, history


def _draft(tmp_path: Path) -> dict:
    from graph_building.tree_write import _load_store

    return _load_store(tmp_path)


def _tree(*nodes: dict) -> dict:
    return {"nodes": list(nodes)}


def _ecg(name: str, formula: str, **extra) -> dict:
    return {
        "action": "add",
        "type": "ECG",
        "node_id": name,
        "Name": name.replace("_", " ").title(),
        "datatype": "float",
        "formula": formula,
        "description": name,
        **_cite(),
        **extra,
    }


def _rule(name: str, formula: str, **extra) -> dict:
    return {
        "action": "add",
        "type": "Rule",
        "node_id": name,
        "Name": f"Rule {name.replace('_', ' ').title()}",
        "formula": formula,
        "description": name,
        **_cite(),
        **extra,
    }


def _diagnosis(name: str, **extra) -> dict:
    return {
        "action": "add",
        "type": "Diagnosis",
        "node_id": name,
        "Name": name.replace("_", " ").title(),
        "description": name,
        **_cite(),
        **extra,
    }


def _good_nodes() -> list[dict]:
    return [
        _ecg("inferior_st", f"{III} > {II}"),
        _rule(
            "rule_inferior",
            "inferior_st",
            outgoing=[{"to": "inferior_mi", "relationship": "results_in"}],
        ),
        _diagnosis("inferior_mi"),
        {
            "action": "add",
            "type": "Qualifier",
            "node_id": "pace_note",
            "Name": "Pace Note",
            "text": "Pacing may distort the ST segment.",
            "activation": "always",
            "effect": {"kind": "interpret", "how": "Pacing can distort ST segments."},
            "description": "Pacing",
            "outgoing": [{"to": "inferior_st", "relationship": "qualifies"}],
            **_cite(),
        },
    ]


def test_good_tree_commits_once_and_show_subtree_prints_children(tmp_path: Path):
    graph = _builder()
    propose, _revise, history = _bound(graph, tmp_path)
    message = propose.invoke(_tree(*_good_nodes()))
    assert message.startswith("Wrote 4 nodes, modified 0, ")
    assert "no longer staged" not in message
    assert "OK inferior_st" in message
    assert "OK rule_inferior" in message
    assert "OK inferior_mi" in message
    assert graph.G.has_edge(III, "inferior_st")
    assert graph.G.get_edge_data(III, "inferior_st")["relationship"] == "derived_from"
    assert graph.G.get_edge_data("inferior_st", "rule_inferior")["relationship"] == "triggers"
    assert graph.G.get_edge_data("rule_inferior", "inferior_mi")["relationship"] == "results_in"
    assert graph.G.get_edge_data("pace_note", "inferior_st")["relationship"] == "qualifies"
    assert "pace_note" not in str(graph.G.nodes["inferior_st"].get("formula"))
    assert len(history.events()) == 4
    assert load_provenance(tmp_path)["sources"]["Book"]["nodes_created"] == 4
    assert not _draft(tmp_path)["draft"]

    view = _tool(get_graph_analysis_tools(graph), "show_subtree")
    printed = view.invoke({"node_id": "inferior_mi"})
    assert "rule_inferior [Rule]" in printed
    assert "inferior_st [ECG]" in printed
    assert "results_in rule_inferior" in printed
    host = view.invoke({"node_id": "inferior_st"})
    assert "qualifies pace_note" in host
    assert "activation: always" in host


def test_bad_quote_writes_nothing_and_returns_the_section(tmp_path: Path):
    graph = _builder()
    body = ("alpha " * 40) + "UNIQUE_TAIL_MARKER_ZZZ"
    _bind(graph, body)
    propose, _revise, _history = _bound(graph, tmp_path)
    node = _ecg("inferior_st", f"{III} > {II}")
    node["quote"] = {**_span("alpha", body=body), "text": "not in the book"}
    message = propose.invoke(_tree(node))
    assert message.startswith("Nothing written. Draft kept")
    assert "view_draft" in message
    assert "nodes[0].findings" in message
    assert "not in the book" in message
    assert "Section text of" not in message
    assert "UNIQUE_TAIL_MARKER_ZZZ" not in message
    assert "Section length is" in message
    assert not graph.G.has_node("inferior_st")
    assert _draft(tmp_path)["draft"]


def test_illegal_edge_writes_nothing(tmp_path: Path):
    graph = _builder()
    propose, _revise, _history = _bound(graph, tmp_path)
    message = propose.invoke(
        _tree(
            _ecg(
                "inferior_st",
                f"{III} > {II}",
                outgoing=[{"to": "inferior_mi", "relationship": "results_in"}],
            ),
            _diagnosis("inferior_mi"),
        )
    )
    assert message.startswith("Nothing written.")
    assert "not allowed" in message
    assert "Rule -results_in-> Diagnosis" in message
    assert not graph.G.has_node("inferior_st")
    assert not graph.G.has_node("inferior_mi")


def test_extra_formula_child_fails_until_the_rule_formula_names_it(tmp_path: Path):
    graph = _builder()
    propose, tools, _history = _bound(graph, tmp_path)
    first = propose.invoke(
        _tree(
            _ecg("inferior_st", f"{III} > {II}"),
            _rule(
                "rule_inferior",
                "inferior_st",
                outgoing=[{"to": "inferior_mi", "relationship": "results_in"}],
            ),
            _diagnosis("inferior_mi"),
        )
    )
    assert first.startswith("Wrote 3 nodes")

    rejected = propose.invoke(
        _tree(
            _ecg(
                "anterior_st",
                f"{V2} > 1",
                outgoing=[{"to": "rule_inferior", "relationship": "triggers"}],
            )
        )
    )
    assert rejected.startswith("Nothing written.")
    assert "formula names inferior_st" in rejected
    assert "formula children are" in rejected
    assert "anterior_st" in rejected
    assert not graph.G.has_node("anterior_st")
    assert graph.G.nodes["rule_inferior"]["formula"] == "inferior_st"
    assert tools["discard_draft"].invoke({}) == "Discarded the draft (1 node)."

    accepted = propose.invoke(
        _tree(
            _ecg("anterior_st", f"{V2} > 1"),
            {
                "action": "modify",
                "node_id": "rule_inferior",
                "formula": "inferior_st and anterior_st",
                **_cite(),
            },
        )
    )
    assert accepted.startswith("Wrote 1 node, modified 1,")
    assert "Draft: committed" in accepted
    assert not _draft(tmp_path)["draft"]
    assert graph.G.nodes["rule_inferior"]["formula"] == "inferior_st and anterior_st"
    children = {
        pred
        for pred in graph.G.predecessors("rule_inferior")
        if graph.G.get_edge_data(pred, "rule_inferior")["relationship"] == "triggers"
    }
    assert children == {"inferior_st", "anterior_st"}


def test_remove_edge_cannot_disconnect_a_formula_child(tmp_path: Path):
    graph = _builder()
    propose, _revise, _history = _bound(graph, tmp_path)
    staged_rule = propose.invoke(
        _tree(_ecg("inferior_st", f"{III} > {II}"), _rule("rule_inferior", "inferior_st"))
    )
    assert staged_rule.startswith("Wrote"), staged_rule
    assert not any(
        (graph.G.get_edge_data("rule_inferior", succ) or {}).get("relationship") == "results_in"
        for succ in graph.G.successors("rule_inferior")
    )
    message = propose.invoke(
        _tree(
            {
                "action": "modify",
                "node_id": "rule_inferior",
                "remove_edges": [
                    {"from": "inferior_st", "to": "rule_inferior", "relationship": "triggers"}
                ],
                **_cite(),
            }
        )
    )
    assert "Nothing written." in message
    assert "Disconnected inferior_st" in message
    assert graph.G.has_edge("inferior_st", "rule_inferior")


def test_propose_tree_removes_a_non_formula_edge(tmp_path: Path):
    graph = _builder()
    propose, _tools, _history = _bound(graph, tmp_path)
    nodes = _good_nodes()
    nodes[-1]["outgoing"].append({"to": "inferior_mi", "relationship": "qualifies"})
    wrote = propose.invoke(_tree(*nodes))
    assert wrote.startswith("Wrote"), wrote
    assert graph.G.has_edge("pace_note", "inferior_st")
    assert graph.G.has_edge("pace_note", "inferior_mi")
    message = propose.invoke(
        _tree(
            {
                "action": "modify",
                "node_id": "pace_note",
                "remove_edges": [
                    {"from": "pace_note", "to": "inferior_st", "relationship": "qualifies"}
                ],
                **_cite(),
            }
        )
    )
    assert "Nothing written" not in message
    assert not graph.G.has_edge("pace_note", "inferior_st")
    assert graph.G.has_edge("pace_note", "inferior_mi")
    edge = graph.G.get_edge_data("pace_note", "inferior_mi")
    assert (edge or {}).get("relationship") == "qualifies"


def test_propose_tree_retypes_an_edge(tmp_path: Path):
    graph = _builder()
    propose, _tools, _history = _bound(graph, tmp_path)
    nodes = _good_nodes()
    nodes[-1]["outgoing"].append({"to": "posterior_note", "relationship": "qualifies"})
    nodes.append(
        {
            "action": "add",
            "type": "Qualifier",
            "node_id": "posterior_note",
            "Name": "Posterior Note",
            "text": "Posterior leads are not on this tracing.",
            "activation": "triggered",
            "effect": {"kind": "interpret", "how": "Posterior leads are absent from this tracing."},
            "description": "Posterior",
            "incoming": [{"from": "rule_inferior", "relationship": "triggers"}],
            "outgoing": [{"to": "inferior_mi", "relationship": "qualifies"}],
            **_cite(),
        }
    )
    wrote = propose.invoke(_tree(*nodes))
    assert wrote.startswith("Wrote"), wrote
    edge = graph.G.get_edge_data("pace_note", "posterior_note")
    assert (edge or {}).get("relationship") == "qualifies"
    message = propose.invoke(
        _tree(
            {
                "action": "modify",
                "node_id": "pace_note",
                "remove_edges": [
                    {
                        "from": "pace_note",
                        "to": "posterior_note",
                        "relationship": "qualifies",
                    }
                ],
                "outgoing": [{"to": "posterior_note", "relationship": "triggers"}],
                **_cite(),
            }
        )
    )
    assert "Nothing written" not in message, message
    edge = graph.G.get_edge_data("pace_note", "posterior_note")
    assert (edge or {}).get("relationship") == "triggers"


def test_unknown_endpoint_lists_three_closest_names(tmp_path: Path):
    graph = _builder()
    propose, _revise, _history = _bound(graph, tmp_path)
    message = propose.invoke(
        _tree(
            _ecg(
                "inferior_st",
                f"{III} > {II}",
                outgoing=[{"to": "ST_devation_J_point_lead_III", "relationship": "derived_from"}],
            )
        )
    )
    assert "Nothing written." in message
    assert "Closest:" in message
    assert III in message
    assert not graph.G.has_node("inferior_st")


def test_failed_commit_keeps_the_draft_and_a_patch_commits_it(tmp_path: Path):
    graph = _builder()
    propose, tools, _history = _bound(graph, tmp_path)
    bad = _ecg("inferior_st", f"{III} > {II}")
    bad["quote"] = {**_span(), "text": "not in the book"}
    failed = propose.invoke(_tree(bad, _diagnosis("inferior_mi")))
    assert failed.startswith("Nothing written. Draft kept")
    assert "inferior_st (draft-only)" in failed
    assert not graph.G.has_node("inferior_mi")
    store = _draft(tmp_path)
    assert store["schema_version"] == 3
    assert set(store["draft"]) == {"inferior_st", "inferior_mi"}

    dropped = tools["remove_from_draft"].invoke({"node_ids": ["inferior_st"]})
    assert dropped.startswith("Removed inferior_st from the draft.")
    assert "Wrote 1 node" in dropped
    assert graph.G.has_node("inferior_mi")
    assert not graph.G.has_node("inferior_st")
    assert not _draft(tmp_path)["draft"]

    again = _ecg("lateral_st", f"{V2} > 1")
    again["quote"] = {**_span(), "text": "not in the book"}
    second = propose.invoke(_tree(again))
    assert second.startswith("Nothing written. Draft kept")
    assert "lateral_st" in second
    patched = propose.invoke(
        _tree({"action": "modify", "node_id": "lateral_st", "quote": _span()})
    )
    assert patched.startswith("Wrote 1 node, modified 0,")
    assert "Draft: committed 1 node (lateral_st)." in patched
    assert graph.G.has_node("lateral_st")
    assert not _draft(tmp_path)["draft"]


def test_triggered_qualifier_needs_a_trigger_until_a_patch_adds_one(tmp_path: Path):
    graph = _builder()
    propose, _tools, _history = _bound(graph, tmp_path)
    message = propose.invoke(
        _tree(
            _rule(
                "rule_inferior",
                f"{III} > 1",
                outgoing=[{"to": "inferior_mi", "relationship": "results_in"}],
            ),
            _diagnosis("inferior_mi"),
            {
                "action": "add",
                "type": "Qualifier",
                "node_id": "only_if_inferior",
                "Name": "Only If Inferior",
                "text": "Comment applies only after the inferior rule fires.",
                "activation": "triggered",
                "effect": {"kind": "interpret", "how": "Watch for this only after inferior ST fires."},
                "outgoing": [{"to": "inferior_mi", "relationship": "qualifies"}],
                **_cite(),
            },
        )
    )
    assert "Nothing written." in message
    assert "only_if_inferior" in message
    assert "boolean" in message.lower() or "trigger" in message.lower()
    assert not graph.G.has_node("inferior_mi")

    fixed = propose.invoke(
        _tree(
            {
                "action": "modify",
                "node_id": "only_if_inferior",
                "incoming": [{"from": "rule_inferior", "relationship": "triggers"}],
            }
        )
    )
    assert fixed.startswith("Wrote 3 nodes, modified 0,")
    assert graph.G.get_edge_data("rule_inferior", "only_if_inferior")["relationship"] == "triggers"


def test_second_propose_patches_the_same_draft(tmp_path: Path):
    graph = _builder()
    propose, _tools, _history = _bound(graph, tmp_path)
    first = _ecg("inferior_st", f"{III} > {II}")
    first["quote"] = {**_span(), "text": "not in the book"}
    propose.invoke(_tree(first))
    second = _diagnosis("inferior_mi")
    second["quote"] = {**_span(), "text": "still not in the book"}
    message = propose.invoke(_tree(second))
    assert message.startswith("Nothing written. Draft kept")
    pending = _draft(tmp_path)
    assert set(pending["draft"]) == {"inferior_st", "inferior_mi"}
    assert pending["schema_version"] == 3


def test_view_remove_discard_and_show_subtree_miss(tmp_path: Path):
    graph = _builder()
    propose, tools, _history = _bound(graph, tmp_path)
    assert tools["view_draft"].invoke({}) == "Draft is empty."
    assert tools["discard_draft"].invoke({}) == "Draft is empty."
    missing = tools["remove_from_draft"].invoke({"node_ids": ["t9"]})
    assert "is not in the draft" in missing
    assert "Draft nodes: (none)" in missing
    bad = _ecg("inferior_st", f"{III} > {II}")
    bad["quote"] = {**_span(), "text": "not in the book"}
    propose.invoke(_tree(bad, _diagnosis("inferior_mi")))
    shown = tools["view_draft"].invoke({})
    assert "inferior_st" in shown
    assert "inferior_mi" in shown
    assert "Problems:" in shown
    assert tools["discard_draft"].invoke({}) == "Discarded the draft (2 nodes)."
    assert not _draft(tmp_path)["draft"]
    view = _tool(get_graph_analysis_tools(graph), "show_subtree")
    missing = view.invoke({"node_id": "inferor_mi"})
    assert missing.startswith("Error:")
    assert "Closest:" in missing


def test_old_numbered_pending_file_is_not_converted(tmp_path: Path):
    graph = _builder()
    propose, tools, _history = _bound(graph, tmp_path)
    pending = tmp_path / "pending_tree.json"
    pending.write_text(
        '{"schema_version": 1, "nodes": [{"action": "add", "node_id": "inferior_mi"}]}',
        encoding="utf-8",
    )
    assert tools["view_draft"].invoke({}) == "Draft is empty."
    message = propose.invoke(_tree(_diagnosis("inferior_mi")))
    assert message.startswith("Wrote")
    assert graph.G.has_node("inferior_mi")
    assert pending.is_file()
    assert not _draft(tmp_path)["draft"]


def test_overlapping_failures_merge_into_one_draft(tmp_path: Path):
    graph = _builder()
    propose, _repair, _history = _bound(graph, tmp_path)
    barrier = threading.Barrier(2)
    results: dict[str, str] = {}

    def fail(key: str, node: dict) -> None:
        barrier.wait()
        results[key] = propose.invoke(_tree(node))

    bad_a = _ecg("inferior_st", f"{III} > {II}")
    bad_a["quote"] = {**_span(), "text": "not in the book"}
    bad_b = _diagnosis("inferior_mi")
    bad_b["quote"] = {**_span(), "text": "also missing"}
    threads = [
        threading.Thread(target=fail, args=("a", bad_a)),
        threading.Thread(target=fail, args=("b", bad_b)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    store = _draft(tmp_path)
    assert set(store["draft"]) == {"inferior_st", "inferior_mi"}
    assert "Nothing written. Draft kept" in results["a"]
    assert "Nothing written. Draft kept" in results["b"]
    assert not graph.G.has_node("inferior_st")
    assert not graph.G.has_node("inferior_mi")


def test_spaced_node_id_stays_in_the_draft_until_discarded(tmp_path: Path):
    graph = _builder()
    propose, tools, _history = _bound(graph, tmp_path)
    message = propose.invoke(
        _tree(
            _diagnosis("inferior mi"),
            _rule(
                "rule_inferior",
                III,
                outgoing=[{"to": "inferior mi", "relationship": "results_in"}],
            ),
        )
    )
    assert message.startswith("Nothing written. Draft kept")
    assert "0 problems" not in message
    assert "nodes[0].node_id" in message
    assert "must be snake_case" in message
    assert tools["discard_draft"].invoke({}).startswith("Discarded the draft")
    fixed = propose.invoke(
        _tree(
            _diagnosis("inferior_mi"),
            _rule(
                "rule_inferior",
                III,
                outgoing=[{"to": "inferior_mi", "relationship": "results_in"}],
            ),
        )
    )
    assert fixed.startswith("Wrote")
    assert graph.G.has_node("inferior_mi")
    assert not graph.G.has_node("inferior mi")
    assert graph.G.has_edge("rule_inferior", "inferior_mi")
    assert not _draft(tmp_path)["draft"]


def test_subtype_of_between_diagnoses_commits(tmp_path: Path):
    graph = _builder()
    propose, _revise, _history = _bound(graph, tmp_path)
    message = propose.invoke(
        _tree(
            _diagnosis(
                "specific_dx",
                outgoing=[{"to": "broad_dx", "relationship": "subtype_of"}],
            ),
            _diagnosis("broad_dx"),
        )
    )
    assert message.startswith("Wrote"), message
    edge = graph.G.get_edge_data("specific_dx", "broad_dx")
    assert edge["relationship"] == "subtype_of"
    assert edge["relation"] == "subtype_of"
    assert edge["sources"]


def test_subtype_of_rejects_the_wrong_pair_a_self_loop_and_a_cycle(tmp_path: Path):
    graph = _builder()
    propose, tools, _history = _bound(graph, tmp_path)
    wrong = propose.invoke(
        _tree(
            _ecg(
                "inferior_st",
                f"{III} > {II}",
                outgoing=[{"to": "other_st", "relationship": "subtype_of"}],
            ),
            _ecg("other_st", f"{II} > 0"),
        )
    )
    assert wrong.startswith("Nothing written.")
    assert "Diagnosis -subtype_of-> Diagnosis" in wrong
    assert not graph.G.has_node("inferior_st")
    assert tools["discard_draft"].invoke({}).startswith("Discarded")

    loop = propose.invoke(
        _tree(
            _diagnosis(
                "broad_dx",
                outgoing=[{"to": "broad_dx", "relationship": "subtype_of"}],
            ),
        )
    )
    assert loop.startswith("Nothing written.")
    assert "connects a node to itself" in loop
    assert not graph.G.has_node("broad_dx")
    assert tools["discard_draft"].invoke({}).startswith("Discarded")

    cycle = propose.invoke(
        _tree(
            _diagnosis(
                "specific_dx",
                outgoing=[{"to": "broad_dx", "relationship": "subtype_of"}],
            ),
            _diagnosis(
                "broad_dx",
                outgoing=[{"to": "specific_dx", "relationship": "subtype_of"}],
            ),
        )
    )
    assert cycle.startswith("Nothing written.")
    assert "cycle" in cycle
    assert not graph.G.has_node("specific_dx")
    assert not graph.G.has_node("broad_dx")


def test_propose_tree_requires_action_and_accepts_call_level_thoughts(tmp_path: Path):
    graph = _builder()
    propose, tools, _history = _bound(graph, tmp_path)
    shared = {"thoughts": "Grounded in the section criterion."}
    missing = propose.invoke(
        {
            "thoughts": "One thought for the whole tree.",
            "nodes": [
                {
                    "node_id": "inferior_st",
                    "type": "ECG",
                    "Name": "Inferior St",
                    "datatype": "bool",
                    "formula": f"{III} > {II}",
                    "description": "inferior",
                    **shared,
                    "quote": _span(),
                }
            ],
        }
    )
    assert missing.startswith("Nothing written. Draft kept")
    assert "nodes[0].action is missing" in missing
    assert "use add" in missing
    first = propose.invoke(
        {
            "thoughts": "One thought for the whole tree.",
            "nodes": [
                {
                    "action": "add",
                    "node_id": "inferior_st",
                    "type": "ECG",
                    "Name": "Inferior St",
                    "datatype": "bool",
                    "formula": f"{III} > {II}",
                    "description": "inferior",
                    **shared,
                    "quote": _span(),
                }
            ],
        }
    )
    assert first.startswith("Wrote")
    second = propose.invoke(
        {
            "thoughts": "Tweak description only.",
            "nodes": [
                {
                    "action": "modify",
                    "node_id": "inferior_st",
                    "description": "updated inferior",
                }
            ],
        }
    )
    assert "modified 1" in second
    assert graph.G.nodes["inferior_st"]["description"] == "updated inferior"

    graph.define_diagnosis_node(
        "existing_dx",
        "exists",
        [S1],
        quote=_span(),
        Name="Existing Dx",
    )
    bad = propose.invoke(
        _tree(
            {
                "action": "add",
                "node_id": "existing_dx",
                "type": "Diagnosis",
                "Name": "Dup",
                "description": "dup",
                "quote": _span(),
            }
        )
    )
    assert bad.startswith("Nothing written.")
    assert "already on the graph" in bad
    assert "use modify" in bad


def test_formula_resolves_against_a_staged_sibling(tmp_path: Path):
    graph = _builder()
    propose, _repair, _history = _bound(graph, tmp_path)
    message = propose.invoke(
        _tree(
            _ecg("ratio_st", f"{III} > {II}"),
            _ecg("flag_st", "ratio_st > 0", datatype="bool"),
        )
    )
    assert message.startswith("Wrote 2 nodes"), message
    assert graph.G.has_node("ratio_st")
    assert graph.G.has_node("flag_st")
    assert graph.G.has_edge("ratio_st", "flag_st")


def test_formula_on_failed_staged_sibling_says_fix_first(tmp_path: Path):
    graph = _builder()
    propose, _repair, _history = _bound(graph, tmp_path)
    broken = _ecg("ratio_st", f"{III} > {II}")
    broken["datatype"] = "number"
    message = propose.invoke(
        _tree(
            broken,
            _ecg("flag_st", "ratio_st > 0", datatype="bool"),
        )
    )
    assert message.startswith("Nothing written. Draft kept")
    assert "depends on draft node ratio_st; fix ratio_st first" in message
    assert "does not correspond to any existing node" not in message
    assert "nodes[0].datatype" in message
    assert "'number' is invalid; use float, int, str or bool" in message
    assert not graph.G.has_node("ratio_st")
    assert not graph.G.has_node("flag_st")
    assert _draft(tmp_path)["draft"]


def test_datatype_missing_vs_invalid_and_to_node_path_errors(tmp_path: Path):
    graph = _builder()
    propose, tools, _history = _bound(graph, tmp_path)
    missing = _ecg("ratio_st", f"{III} > {II}")
    del missing["datatype"]
    missing_message = propose.invoke(_tree(missing))
    assert missing_message.startswith("Nothing written.")
    assert "nodes[0].datatype is missing" in missing_message
    assert "invalid" not in missing_message.split("nodes[0].datatype", 1)[1].split("\n", 1)[0]

    invalid_message = propose.invoke(
        _tree({"action": "modify", "node_id": "ratio_st", "datatype": "number"})
    )
    assert "nodes[0].datatype 'number' is invalid; use float, int, str or bool" in invalid_message
    assert "is missing" not in invalid_message.split("nodes[0].datatype", 1)[1].split("\n", 1)[0]
    assert tools["discard_draft"].invoke({}).startswith("Discarded")

    edge_message = propose.invoke(
        _tree(
            _rule(
                "rule_x",
                III,
                outgoing=[{"to_node": "dx_x", "relationship": "results_in"}],
            ),
            _diagnosis("dx_x"),
        )
    )
    assert edge_message.startswith("Nothing written.")
    assert "nodes[0].outgoing[0] has no 'to' (got 'to_node')" in edge_message
    assert "each edge needs to and relationship" not in edge_message
    assert "to_node" in edge_message


def test_propose_tree_reports_field_and_edge_errors_together(tmp_path: Path):
    graph = _builder()
    propose, _repair, _history = _bound(graph, tmp_path)
    broken = _ecg("ratio_st", f"{III} > {II}")
    broken["datatype"] = "number"
    broken["description"] = ""
    message = propose.invoke(
        _tree(
            broken,
            _rule(
                "rule_x",
                "ratio_st > 0",
                outgoing=[{"to": "dx_x", "relationship": "causes"}],
            ),
            _diagnosis("dx_x"),
        )
    )
    assert message.startswith("Nothing written.")
    assert "nodes[0].datatype 'number' is invalid; use float, int, str or bool" in message
    assert "nodes[0].description is missing" in message
    assert "nodes[1].outgoing[0].relationship must be one of derived_from, triggers, results_in, qualifies, subtype_of, got 'causes'" in message


def test_duplicate_node_ids_merge_lists_and_report_scalar_conflicts(tmp_path: Path):
    graph = _builder()
    propose, _tools, _history = _bound(graph, tmp_path)
    merged = propose.invoke(
        _tree(
            _diagnosis(
                "inferior_mi",
                outgoing=[{"to": "broad_dx", "relationship": "subtype_of"}],
            ),
            {
                **_diagnosis("inferior_mi"),
                "outgoing": [{"to": "other_dx", "relationship": "subtype_of"}],
            },
            _diagnosis("broad_dx"),
            _diagnosis("other_dx"),
        )
    )
    assert merged.startswith("Wrote"), merged
    assert graph.G.get_edge_data("inferior_mi", "broad_dx")["relationship"] == "subtype_of"
    assert graph.G.get_edge_data("inferior_mi", "other_dx")["relationship"] == "subtype_of"

    conflict = propose.invoke(
        _tree(
            {
                "action": "modify",
                "node_id": "inferior_mi",
                "description": "first wording",
                **_cite(),
            },
            {
                "action": "modify",
                "node_id": "inferior_mi",
                "description": "second wording",
            },
        )
    )
    assert conflict.startswith("Nothing written. Draft kept")
    assert "description conflicts with the draft" in conflict
    assert "first wording" in conflict
    assert "second wording" in conflict
    assert graph.G.nodes["inferior_mi"]["description"] == "inferior_mi"
    store = _draft(tmp_path)
    assert store["draft"]["inferior_mi"]["description"] == "first wording"


def test_add_on_a_draft_node_asks_for_modify(tmp_path: Path):
    graph = _builder()
    propose, _tools, _history = _bound(graph, tmp_path)
    bad = _ecg("inferior_st", f"{III} > {II}")
    bad["quote"] = {**_span(), "text": "not in the book"}
    propose.invoke(_tree(bad))
    again = propose.invoke(_tree(_ecg("inferior_st", f"{III} > {II}")))
    assert "already in the draft, use modify" in again
    assert "Closest:" in again


def test_draft_status_line_names_nodes_problems_and_draft_only(tmp_path: Path):
    from graph_building.context_editing import ContextEditingMiddleware
    from graph_building.context_offload import STATE_MESSAGE_ID
    from graph_building.tree_write import draft_status_line
    from langchain_core.messages import HumanMessage

    graph = _builder()
    propose, _tools, _history = _bound(graph, tmp_path)
    assert draft_status_line(tmp_path, graph) == ""
    bad = _ecg("inferior_st", f"{III} > {II}")
    bad["quote"] = {**_span(), "text": "not in the book"}
    propose.invoke(_tree(bad, _diagnosis("inferior_mi")))
    line = draft_status_line(tmp_path, graph)
    assert line.startswith("Draft: 2 nodes,")
    assert "not on the graph" in line
    middleware = ContextEditingMiddleware(
        tmp_path,
        context_length=1050000,
        inject_status=True,
        graph=graph,
    )
    update = middleware.before_model({"messages": [HumanMessage(content="build", id="human")]})
    messages = update["messages"]
    state = next(
        message for message in messages if getattr(message, "id", None) == STATE_MESSAGE_ID
    )
    assert "Draft:" in state.content
    assert "not on the graph" in state.content
    for message in messages:
        if getattr(message, "id", None) == STATE_MESSAGE_ID:
            continue
        assert "Draft:" not in str(getattr(message, "content", "") or "")
